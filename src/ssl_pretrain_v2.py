#!/usr/bin/env python3
"""ssl_pretrain_v2.py - (v2: thread-based loader, no DataLoader workers) self-supervised masked-reconstruction pretraining of a U-Net on unlabeled OHS patches (all 32 bands).

Random 16x16 blocks of the (standardised) input are zeroed and the network must reconstruct the missing pixels in all 32 bands; the loss is the mean
squared error on masked, valid pixels. Augmentation is applied ON THE FLY (nothing is stored):
  --families none                                        pretraining set U (original patches only)
  --families spatial,spectral,noise,mixing,combined      pretraining set U u U_f (each sample is augmented with probability --p-aug)
Only the training scenes of the index are used (scene split from patch_ohs_v2.py).

Usage (pilot):  python3 -I ssl_pretrain_v1.py --data /workspace/data/ohs_unlabeled --index /workspace/data/ohs_index_v2 --out /workspace/runs/ssl_orig --families none --epochs 1 --max-steps 20
Usage (real):   ... --out /workspace/runs/ssl_aug --families spatial,spectral,noise,mixing,combined --epochs 50
"""
import argparse, csv, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ohs_data_v1 import UnlabeledPatches, FAMILIES
from ohs_models_v1 import UNet

class Wrap(Dataset):
    def __init__(self, src): self.src = src; self.epoch = 0
    def __len__(self): return len(self.src)
    def __getitem__(self, i):
        x, v, _ = self.src.get(i, self.epoch); return torch.from_numpy(x), torch.from_numpy(v)


def batches(ds, bs, ep, seed, pool, prefetch):
    """Thread-based loader (no shared memory needed): the patches of the next batches are read and augmented in parallel while the GPU trains."""
    idx = np.random.default_rng([seed, ep, 999]).permutation(len(ds)); nb = len(ds) // bs
    def make(b):
        items = list(pool.map(ds.__getitem__, idx[b * bs:(b + 1) * bs]))
        return torch.stack([t[0] for t in items]), torch.stack([t[1] for t in items])
    ex = ThreadPoolExecutor(prefetch); fut = [ex.submit(make, b) for b in range(min(prefetch, nb))]
    for b in range(nb):
        out = fut[b].result(); fut[b] = None
        if b + prefetch < nb: fut.append(ex.submit(make, b + prefetch))
        yield out
    ex.shutdown()

def block_mask(b, h, w, block, ratio, dev):
    g = (torch.rand(b, 1, h // block, w // block, device=dev) < ratio).float()
    return F.interpolate(g, scale_factor=block, mode='nearest')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--index', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--families', default='none'); ap.add_argument('--p-aug', type=float, default=0.5); ap.add_argument('--drop-mode', default='interp')
    ap.add_argument('--crop', type=int, default=128); ap.add_argument('--block', type=int, default=16); ap.add_argument('--mask-ratio', type=float, default=0.5)
    ap.add_argument('--epochs', type=int, default=50); ap.add_argument('--batch', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--base', type=int, default=64); ap.add_argument('--threads', type=int, default=48); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--prefetch', type=int, default=4); ap.add_argument('--max-steps', type=int, default=0, help='stop after this many steps (smoke test)'); ap.add_argument('--max-patches', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
    fams = [] if a.families in ('', 'none') else a.families.split(',')
    assert all(f in FAMILIES for f in fams), fams
    src = UnlabeledPatches(a.data, a.index, 'train', fams, a.p_aug, a.crop, a.drop_mode, a.seed, a.max_patches); ds = Wrap(src)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model = UNet(32, 32, a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = len(ds) // a.batch; total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(total, 1), pct_start=0.05)
    print('device %s | train patches %d | families %s | steps/epoch %d | params %.1f M' % (dev, len(ds), fams or 'none', steps_per_epoch, sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    pool = ThreadPoolExecutor(a.threads)
    log = open(os.path.join(a.out, 'train_log.csv'), 'w', newline=''); lw = csv.writer(log); lw.writerow(['epoch', 'step', 'loss', 'seconds']); step = 0; t0 = time.time()
    for ep in range(a.epochs):
        ds.epoch = ep; ds.src.cache.clear()
        run = []; model.train()
        for x, v in batches(ds, a.batch, ep, a.seed, pool, a.prefetch):
            x = x.to(dev, non_blocking=True); v = v.to(dev, non_blocking=True).unsqueeze(1); m = block_mask(x.shape[0], x.shape[2], x.shape[3], a.block, a.mask_ratio, dev)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')): out = model(x * (1 - m))
            w = m * v; loss = (((out.float() - x) ** 2).mean(1, keepdim=True) * w).sum() / w.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step < total - 1: sched.step()
            step += 1; run.append(loss.item())
            if step % 20 == 0: print('epoch %d step %d loss %.4f | %.0f s' % (ep, step, np.mean(run[-20:]), time.time() - t0), flush=True)
            if a.max_steps and step >= a.max_steps: break
        lw.writerow([ep, step, round(float(np.mean(run)) if run else float('nan'), 5), round(time.time() - t0)]); log.flush()
        torch.save({'model': model.state_dict(), 'args': vars(a), 'epoch': ep}, os.path.join(a.out, 'last.pt'))
        if a.max_steps and step >= a.max_steps: break
    print('saved', os.path.join(a.out, 'last.pt'))

if __name__ == '__main__':
    main()
