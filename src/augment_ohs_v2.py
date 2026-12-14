#!/usr/bin/env python3
"""augment_ohs_v2.py - Objective 1 augmentation (5 families) on indexed OHS patches. Every output patch keeps all 32 bands.

v2 changes: spatial never returns an exact copy of the source; band dropout is filled by interpolation by default (--drop-mode zero restores zero-fill).
Families (parameters as in the report): spatial (D4 + optional crop 0.7-1.0), spectral (band dropout 0.1-0.3, shift +-1 band),
noise (per-band Gaussian, 0.01-0.05 of band std), mixing (CutMix box ratio 0.2-0.5), combined (spatial -> spectral -> mixing).
Only patches of --split (default train) are used. Output per family: <out>/<family>.npy, uint16, shape (N, B, P, P).
Metadata: aug_meta.csv (one row per output patch, with parameters, seed and the SAM introduced by the spectral/noise operator).
SAM column: angle between the augmented pixel spectra and the same pixels before the spectral/noise operator (0 for pure geometry;
for crops it is the angle between bilinear and nearest-neighbour resampling).

Usage (pilot first):
  python3 -I augment_ohs_v2.py --data /workspace/data/ohs_unlabeled --index /workspace/data/ohs_index --out /workspace/data/ohs_aug_pilot --max-patches 500
"""
import argparse, csv, json, os, shutil, sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_ohs_v2 import parse_hdr, open_scene

FAMS = ['spatial', 'spectral', 'noise', 'mixing', 'combined']

def sam_deg(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0); ok = den > 0
    if not ok.any(): return 0.0
    c = np.clip((a * b).sum(0)[ok] / den[ok], -1, 1)
    return float(np.degrees(np.arccos(c)).mean())

def fit(z, P):
    z = z[:, :P, :P]
    if z.shape[1] < P or z.shape[2] < P: z = np.pad(z, ((0, 0), (0, P - z.shape[1]), (0, P - z.shape[2])), mode='edge')
    return z

def op_spatial(x, rng):
    P = x.shape[1]; k = int(rng.integers(4)); flip = bool(rng.integers(2)); do_crop = rng.random() < 0.5
    if not do_crop and k == 0 and not flip: k = int(rng.integers(1, 4))     # v2: never return an exact copy of the source
    y = np.rot90(x, k, axes=(1, 2))
    if flip: y = y[:, :, ::-1]
    prm = {'rot90': k, 'flip': int(flip), 'crop': 1.0}; sam = 0.0
    if do_crop:
        s = float(rng.uniform(0.7, 1.0)); c = max(8, int(round(s * P)))
        r0 = int(rng.integers(0, P - c + 1)); c0 = int(rng.integers(0, P - c + 1))
        crop = y[:, r0:r0 + c, c0:c0 + c]; f = (1, P / c, P / c)
        z = fit(ndimage.zoom(crop, f, order=1), P); z0 = fit(ndimage.zoom(crop, f, order=0), P)
        sam = sam_deg(z, z0); y = z; prm['crop'] = round(s, 3)
    return np.ascontiguousarray(y, dtype=np.float32), prm, sam

def op_spectral(x, rng, drop_mode='zero'):
    B = x.shape[0]; p = float(rng.uniform(0.1, 0.3)); d = int(rng.integers(-1, 2))
    y = x[np.clip(np.arange(B) + d, 0, B - 1)] if d else x.copy()
    keep = rng.random(B) >= p
    if drop_mode == 'interp' and keep.any():       # fill dropped bands from the nearest kept bands (spectrally smooth)
        kidx = np.where(keep)[0]
        for b in np.where(~keep)[0]:
            lo = kidx[kidx < b]; hi = kidx[kidx > b]
            if len(lo) and len(hi):
                wl = (hi[0] - b) / float(hi[0] - lo[-1]); y[b] = wl * y[lo[-1]] + (1 - wl) * y[hi[0]]
            else: y[b] = y[(lo[-1] if len(lo) else hi[0])]
    else: y = y * keep[:, None, None].astype(np.float32)
    return y, {'drop_p': round(p, 3), 'n_dropped': int((~keep).sum()), 'shift': d}, sam_deg(y, x)

def op_noise(x, rng, std):
    lam = float(rng.uniform(0.01, 0.05))
    eps = rng.standard_normal(x.shape).astype(np.float32) * (lam * std)[:, None, None].astype(np.float32)
    y = np.where(x > 0, np.clip(x + eps, 1, 65535), 0).astype(np.float32)
    return y, {'lambda': round(lam, 4)}, sam_deg(y, x)

def op_mix(x, rng, x2):
    P = x.shape[1]; r = float(rng.uniform(0.2, 0.5)); asp = float(rng.uniform(0.5, 2.0))
    bh = int(min(P, max(8, round(np.sqrt(r * asp) * P)))); bw = int(min(P, max(8, round(r * P * P / bh))))
    y0 = int(rng.integers(0, P - bh + 1)); x0 = int(rng.integers(0, P - bw + 1))
    y = x.copy(); y[:, y0:y0 + bh, x0:x0 + bw] = x2[:, y0:y0 + bh, x0:x0 + bw]
    return y, {'ratio': round(bh * bw / P / P, 3), 'box': [y0, x0, bh, bw]}, 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--index', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='train'); ap.add_argument('--families', default=','.join(FAMS))
    ap.add_argument('--drop-mode', default='interp', choices=['zero', 'interp'], help='band dropout: zero-fill (report) or interpolate from neighbouring bands')
    ap.add_argument('--max-patches', type=int, default=0, help='0 = all patches of the split'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); fams = [f for f in a.families.split(',') if f]; assert all(f in FAMS for f in fams)
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(a.index, 'split.json'))); P = int(cfg['patch'])
    std = np.array(json.load(open(os.path.join(a.index, 'band_stats.json')))['std'], dtype=np.float32)
    rows = [r for r in csv.DictReader(open(os.path.join(a.index, 'patch_index.csv'))) if r['split'] == a.split]
    if a.max_patches and len(rows) > a.max_patches:
        keep = sorted(np.random.default_rng(a.seed).choice(len(rows), a.max_patches, replace=False)); rows = [rows[i] for i in keep]
    N = len(rows); B = len(std)
    need = N * B * P * P * 2 * len(fams); free = shutil.disk_usage(a.out).free
    print('patches: %d | families: %s | output ~%.1f GB | free %.0f GB' % (N, fams, need / 1e9, free / 1e9))
    if need > 0.9 * free: raise SystemExit('not enough free disk space')
    cache = {}
    def scene(n):
        if n not in cache:
            h = parse_hdr(os.path.join(a.data, n + '.hdr')); cache[n] = open_scene(os.path.join(a.data, n + '.dat'), h)
        return cache[n]
    def load(r): return np.array(scene(r['scene'])[:, int(r['row']):int(r['row']) + P, int(r['col']):int(r['col']) + P], dtype=np.float32)
    outs = {f: np.lib.format.open_memmap(os.path.join(a.out, f + '.npy'), mode='w+', dtype='<u2', shape=(N, B, P, P)) for f in fams}
    meta = []; prng = np.random.default_rng([a.seed, 999]); t0 = time.time()
    for i, r in enumerate(rows):
        x = load(r)
        j = i
        for _ in range(30):                                   # partner for mixing: another patch, preferably another scene
            j = int(prng.integers(N))
            if j != i and rows[j]['scene'] != r['scene']: break
        if j == i: j = (i + 1) % N
        x2 = load(rows[j]); pr = rows[j]
        for fi, f in enumerate(fams):
            rng = np.random.default_rng([a.seed, i, FAMS.index(f)]); prm = {}; sam = 0.0; partner = ''
            if f == 'spatial': y, prm, sam = op_spatial(x, rng)
            elif f == 'spectral': y, prm, sam = op_spectral(x, rng, a.drop_mode)
            elif f == 'noise': y, prm, sam = op_noise(x, rng, std)
            elif f == 'mixing': y, prm, sam = op_mix(x, rng, x2); partner = '%s:%s:%s' % (pr['scene'], pr['row'], pr['col'])
            else:
                y, p1, _ = op_spatial(x, rng); y, p2, sam = op_spectral(y, rng, a.drop_mode); y, p3, _ = op_mix(y, rng, x2)
                prm = {'spatial': p1, 'spectral': p2, 'mixing': p3}; partner = '%s:%s:%s' % (pr['scene'], pr['row'], pr['col'])
            outs[f][i] = np.clip(np.rint(y), 0, 65535).astype('<u2')
            meta.append([f, i, r['scene'], r['row'], r['col'], partner, a.seed, json.dumps(prm), round(sam, 4)])
        if (i + 1) % 50 == 0 or i + 1 == N:
            el = time.time() - t0; print('%d/%d patches | %.1f s | ETA %.0f s' % (i + 1, N, el, el / (i + 1) * (N - i - 1)), flush=True)
    for m in outs.values(): m.flush()
    with open(os.path.join(a.out, 'aug_meta.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['family', 'k', 'scene', 'row', 'col', 'mix_partner', 'seed', 'params', 'sam_deg']); w.writerows(meta)
    json.dump({'patch': P, 'bands': B, 'n': N, 'split': a.split, 'families': fams, 'seed': a.seed, 'index': os.path.abspath(a.index)},
              open(os.path.join(a.out, 'aug_config.json'), 'w'), indent=1)
    print('done ->', a.out)

if __name__ == '__main__':
    main()
