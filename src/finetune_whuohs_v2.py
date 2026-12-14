#!/usr/bin/env python3
"""finetune_whuohs_v2.py - segmentation fine-tuning / training from scratch on WHU-OHS and mIoU scoring.

Data: extracted WHU-OHS folders (see the layout below). Label 0 is treated as unlabeled and ignored (assumption: 24 classes = ids 1..24).
Inputs are standardised with the statistics of the WHU-OHS TRAINING images used here (computed once, saved as whu_stats.json).
No model selection: the schedule is fixed and the last epoch is scored on the official val and test sets, so the leaky val set cannot pick a model.
mIoU = mean IoU over the classes that occur in the ground truth of the scored set.
--init scratch | path to last.pt of ssl_pretrain_v1.py ; --label-frac 0.01/0.1/1.0 uses that share of the training images ; --seed for repeats.

Expected layout under --root (any sub-folders work, files are matched by name):
  tr_image/  *.tif   tr/label/*.tif     val/image/*.tif  val/label/*.tif     ts_image/ *.tif   ts/label/*.tif
Usage: python3 -I finetune_whuohs_v2.py --root /workspace/data/whu_ohs/extracted --index-data /workspace/data/ohs_unlabeled --out /workspace/runs/ft_scratch --init scratch --label-frac 0.1 --epochs 30
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ohs_data_v2 import WHUPairs, index_tifs, compute_stats
from ohs_models_v1 import UNet, load_pretrained
NC = 24

class Wrap(Dataset):
    def __init__(self, src, train, seed): self.src = src; self.train = train; self.seed = seed; self.epoch = 0
    def __len__(self): return len(self.src)
    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None
        x, y = self.src.get(i, self.train, rng); return torch.from_numpy(x), torch.from_numpy(y)

@torch.no_grad()
def evaluate(model, ds, dev, workers, bs=8):
    model.eval(); conf = torch.zeros(NC, NC, dtype=torch.long, device=dev)
    for x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        x = x.to(dev); y = y.to(dev)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')): p = model(x).argmax(1)
        k = y != 255; conf += torch.bincount(y[k] * NC + p[k], minlength=NC * NC).reshape(NC, NC)
    conf = conf.double().cpu(); tp = conf.diag(); gt = conf.sum(1); pr = conf.sum(0); iou = tp / (gt + pr - tp).clamp(min=1); present = gt > 0
    return {'miou': float(iou[present].mean()) if present.any() else float('nan'), 'oa': float(tp.sum() / conf.sum().clamp(min=1)), 'iou': [round(float(v), 4) for v in iou], 'n_classes_present': int(present.sum())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--init', default='scratch')
    ap.add_argument('--label-frac', type=float, default=1.0); ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--base', type=int, default=64); ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max-train-images', type=int, default=0)
    ap.add_argument('--max-eval-images', type=int, default=0); ap.add_argument('--max-steps', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); r = a.root
    tr_img = [os.path.join(r, 'tr_image')]; tr_lab = [os.path.join(r, 'tr', 'label')]
    # statistics from the training images that have labels
    stats_path = os.path.join(a.out, 'whu_stats.json'); pairs = sorted(set(index_tifs(tr_img)) & set(index_tifs(tr_lab)))
    assert pairs, 'no training image/label pairs found under %s' % r
    if os.path.exists(os.path.join(os.path.dirname(a.out.rstrip('/')), 'whu_stats.json')): stats_path = os.path.join(os.path.dirname(a.out.rstrip('/')), 'whu_stats.json')
    if os.path.exists(stats_path): s = json.load(open(stats_path)); mean = np.array(s['mean'], np.float32); std = np.array(s['std'], np.float32)
    else:
        imgs = index_tifs(tr_img); mean, std = compute_stats([imgs[n] for n in pairs], 200, a.seed)
        json.dump({'mean': mean.tolist(), 'std': std.tolist(), 'n_images': len(pairs)}, open(stats_path, 'w'))
    train = WHUPairs(tr_img, tr_lab, mean, std, a.crop, a.label_frac, a.seed, a.max_train_images)
    val = WHUPairs(os.path.join(r, 'val', 'image'), os.path.join(r, 'val', 'label'), mean, std, a.crop, 1.0, a.seed, a.max_eval_images)
    test = WHUPairs([os.path.join(r, 'ts_image')], [os.path.join(r, 'ts', 'label')], mean, std, a.crop, 1.0, a.seed, a.max_eval_images)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model = UNet(32, NC, a.base).to(dev)
    if a.init != 'scratch': miss, unexp = load_pretrained(model, a.init); print('loaded', a.init, '| missing', miss, '| unexpected', unexp)
    print('device %s | train images %d (label-frac %.2f) | val %d | test %d' % (dev, len(train), a.label_frac, len(val), len(test)), flush=True)
    tds = Wrap(train, True, a.seed); spe = max(1, len(tds) // a.batch); total = a.epochs * spe
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    step = 0; t0 = time.time()
    for ep in range(a.epochs):
        tds.epoch = ep; model.train(); run = []
        for x, y in DataLoader(tds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=len(tds) >= a.batch):
            x = x.to(dev); y = y.to(dev)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')): out = model(x)
            loss = F.cross_entropy(out.float(), y, ignore_index=255); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step < total - 1: sched.step()
            step += 1; run.append(loss.item())
            if a.max_steps and step >= a.max_steps: break
        print('epoch %d loss %.4f | %.0f s' % (ep, np.mean(run), time.time() - t0), flush=True)
        if a.max_steps and step >= a.max_steps: break
    res = {'args': vars(a), 'n_train_images': len(train), 'val': evaluate(model, Wrap(val, False, 0), dev, a.workers), 'test': evaluate(model, Wrap(test, False, 0), dev, a.workers)}
    json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    print('VAL mIoU %.4f | TEST mIoU %.4f (classes present: %d) -> %s' % (res['val']['miou'], res['test']['miou'], res['test']['n_classes_present'], os.path.join(a.out, 'result.json')))

if __name__ == '__main__':
    main()
