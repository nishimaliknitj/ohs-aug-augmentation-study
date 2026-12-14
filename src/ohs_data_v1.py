"""ohs_data_v1.py - numpy-only data helpers shared by ssl_pretrain_v1.py and finetune_whuohs_v1.py (no torch import, so they can be tested anywhere).

UnlabeledPatches: indexed OHS patches (from patch_ohs_v2.py) with on-the-fly augmentation, band-wise z-score from band_stats.json,
                  and a validity mask (nodata = 0).
WHUPairs:         WHU-OHS image/label tif pairs (images (512,512,32) int16 = standardised values x 10000; labels uint8 0..24, 0 = unlabeled).
"""
import csv, json, os, sys
import numpy as np
import tifffile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_ohs_v2 import parse_hdr, open_scene
import augment_ohs_v2 as A

FAMILIES = ['spatial', 'spectral', 'noise', 'mixing', 'combined']

class UnlabeledPatches:
    def __init__(self, data, index, split='train', families=(), p_aug=0.5, crop=128, drop_mode='interp', seed=0, max_patches=0):
        self.data = data; self.families = list(families); self.p_aug = p_aug; self.drop_mode = drop_mode; self.seed = seed
        self.P = int(json.load(open(os.path.join(index, 'split.json')))['patch']); self.crop = min(crop, self.P)
        bs = json.load(open(os.path.join(index, 'band_stats.json')))
        self.mean = np.array(bs['mean'], np.float32); self.std = np.array(bs['std'], np.float32) + 1e-6
        self.rows = [r for r in csv.DictReader(open(os.path.join(index, 'patch_index.csv'))) if r['split'] == split]
        if max_patches: self.rows = self.rows[:max_patches]
        self.cache = {}
    def __len__(self): return len(self.rows)
    def _scene(self, n):
        if n not in self.cache:
            self.cache[n] = open_scene(os.path.join(self.data, n + '.dat'), parse_hdr(os.path.join(self.data, n + '.hdr')))
        return self.cache[n]
    def _load(self, r):
        P = self.P; return np.array(self._scene(r['scene'])[:, int(r['row']):int(r['row']) + P, int(r['col']):int(r['col']) + P], dtype=np.float32)
    def get(self, i, epoch=0):
        rng = np.random.default_rng([self.seed, epoch, i]); x = self._load(self.rows[i]); fam = 'none'
        if self.families and rng.random() < self.p_aug:
            fam = self.families[int(rng.integers(len(self.families)))]
            if fam == 'spatial': x, _, _ = A.op_spatial(x, rng)
            elif fam == 'spectral': x, _, _ = A.op_spectral(x, rng, self.drop_mode)
            elif fam == 'noise': x, _, _ = A.op_noise(x, rng, self.std)
            else:
                x2 = self._load(self.rows[int(rng.integers(len(self.rows)))])
                if fam == 'mixing': x, _, _ = A.op_mix(x, rng, x2)
                else:
                    x, _, _ = A.op_spatial(x, rng); x, _, _ = A.op_spectral(x, rng, self.drop_mode); x, _, _ = A.op_mix(x, rng, x2)
        valid = (x > 0).any(0); c = self.crop
        if c < self.P:
            r0 = int(rng.integers(0, self.P - c + 1)); c0 = int(rng.integers(0, self.P - c + 1))
            x = x[:, r0:r0 + c, c0:c0 + c]; valid = valid[r0:r0 + c, c0:c0 + c]
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]; x = x * valid[None]
        return x.astype(np.float32), valid.astype(np.float32), fam

def index_tifs(roots):
    out = {}
    for root in ([roots] if isinstance(roots, str) else roots):
        for d, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(('.tif', '.tiff')): out[os.path.splitext(f)[0]] = os.path.join(d, f)
    return out

def read_image(path):
    x = tifffile.imread(path)
    assert x.ndim == 3 and 32 in (x.shape[0], x.shape[-1]), 'not a 32-band image: %s %s' % (path, x.shape)
    if x.shape[-1] != 32: x = np.moveaxis(x, 0, -1)
    return x.astype(np.float32) / 1e4                      # (H, W, 32) standardised values

def compute_stats(paths, n=200, seed=0):
    sel = [paths[i] for i in np.random.default_rng(seed).permutation(len(paths))[:n]]; S = np.zeros(32); S2 = np.zeros(32); N = 0
    for p in sel:
        v = read_image(p).reshape(-1, 32).astype(np.float64); S += v.sum(0); S2 += (v ** 2).sum(0); N += len(v)
    mu = S / N; return mu.astype(np.float32), np.sqrt(np.maximum(S2 / N - mu ** 2, 1e-12)).astype(np.float32)

class WHUPairs:
    """Pairs are matched by file name, so a partly downloaded dataset still works (only complete pairs are used)."""
    def __init__(self, img_roots, lab_roots, mean, std, crop=256, frac=1.0, seed=0, max_images=0):
        imgs = index_tifs(img_roots); labs = index_tifs(lab_roots); names = sorted(set(imgs) & set(labs))
        if frac < 1.0 and names:
            keep = np.random.default_rng(seed).permutation(len(names))[:max(1, int(round(frac * len(names))))]; names = [names[i] for i in sorted(keep)]
        if max_images: names = names[:max_images]
        self.names = names; self.imgs = imgs; self.labs = labs; self.mean = mean; self.std = std; self.crop = crop
    def __len__(self): return len(self.names)
    def get(self, i, train, rng=None):
        n = self.names[i]; x = (read_image(self.imgs[n]) - self.mean) / self.std; y = tifffile.imread(self.labs[n]).astype(np.int64) - 1
        y[(y < 0) | (y > 23)] = 255                         # label 0 = unlabeled -> ignore; classes 1..24 -> 0..23
        if train:
            H, W = y.shape; c = self.crop; r0 = int(rng.integers(0, H - c + 1)); c0 = int(rng.integers(0, W - c + 1))
            x = x[r0:r0 + c, c0:c0 + c]; y = y[r0:r0 + c, c0:c0 + c]
            k = int(rng.integers(4)); x = np.rot90(x, k, axes=(0, 1)); y = np.rot90(y, k, axes=(0, 1))
            if rng.integers(2): x = x[:, ::-1]; y = y[:, ::-1]
        return np.ascontiguousarray(np.moveaxis(x, -1, 0), dtype=np.float32), np.ascontiguousarray(y)
