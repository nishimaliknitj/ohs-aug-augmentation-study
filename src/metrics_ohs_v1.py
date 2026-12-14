#!/usr/bin/env python3
"""metrics_ohs_v1.py - Table 1 of the report: spectral fidelity and diversity of each augmentation family.

For every family it compares augmented patches with their source patches (n-eval random patches) and reports
  SAM (deg)   mean of the sam_deg column written by augment_ohs_v1.py
  d_mu (%)    mean over bands of |mu_b(aug)-mu_b(src)| / mu_b(src), averaged over patch pairs
  dC          ||C(aug)-C(src)||_F / B^2, C = band-correlation matrix of the patch (constant bands get correlation 0)
  W           mean 1-D Wasserstein-1 over the PCA components, original patches vs augmented patches
  Div gain %  (dbar(U u U_f) - dbar(U)) / dbar(U), dbar = mean pairwise distance in PCA space
Patch embedding z = [per-band mean, per-band std] of the patch, standardised, then PCA (--pca components, fitted on the originals).
Outputs: table1_real.csv and the LaTeX rows for Table 1 (printed).

Usage:
  python3 -I metrics_ohs_v1.py --data /workspace/data/ohs_unlabeled --aug /workspace/data/ohs_aug_pilot --n-eval 500
"""
import argparse, csv, json, os, sys
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_ohs_v2 import parse_hdr, open_scene

def emb(x):
    f = x.reshape(x.shape[0], -1).astype(np.float64)
    return np.concatenate([f.mean(1), f.std(1)])

def corr(x):
    f = x.reshape(x.shape[0], -1).astype(np.float64); c = np.corrcoef(f)
    return np.nan_to_num(c, nan=0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--aug', required=True)
    ap.add_argument('--n-eval', type=int, default=500); ap.add_argument('--pca', type=int, default=8); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.aug, 'aug_config.json'))); P = cfg['patch']
    meta = list(csv.DictReader(open(os.path.join(a.aug, 'aug_meta.csv'))))
    cache = {}
    def src(scene, r, c):
        if scene not in cache:
            h = parse_hdr(os.path.join(a.data, scene + '.hdr')); cache[scene] = open_scene(os.path.join(a.data, scene + '.dat'), h)
        return np.array(cache[scene][:, int(r):int(r) + P, int(c):int(c) + P], dtype=np.float32)
    res = {}
    for f in cfg['families']:
        rows = [m for m in meta if m['family'] == f]
        if len(rows) > a.n_eval: rows = [rows[i] for i in sorted(np.random.default_rng(a.seed).choice(len(rows), a.n_eval, replace=False))]
        arr = np.load(os.path.join(a.aug, f + '.npy'), mmap_mode='r')
        dmu, dC, z0, z1 = [], [], [], []
        for m in rows:
            x = src(m['scene'], m['row'], m['col']); y = np.array(arr[int(m['k'])], dtype=np.float32)
            mx = x.reshape(x.shape[0], -1).mean(1); my = y.reshape(y.shape[0], -1).mean(1); ok = mx > 0
            dmu.append(100.0 * np.mean(np.abs(my[ok] - mx[ok]) / mx[ok]))
            B = x.shape[0]; dC.append(np.linalg.norm(corr(y) - corr(x)) / B ** 2)
            z0.append(emb(x)); z1.append(emb(y))
        z0 = np.array(z0); z1 = np.array(z1); mu, sd = z0.mean(0), z0.std(0); sd = np.maximum(sd, 0.1 * np.median(sd) + 1e-9)   # floor: near-constant dimensions must not blow up
        a0 = (z0 - mu) / sd; a1 = (z1 - mu) / sd
        _, _, Vt = np.linalg.svd(a0 - a0.mean(0), full_matrices=False); k = min(a.pca, Vt.shape[0])
        p0 = (a0 - a0.mean(0)) @ Vt[:k].T; p1 = (a1 - a0.mean(0)) @ Vt[:k].T
        W = float(np.mean([wasserstein_distance(p0[:, d], p1[:, d]) for d in range(k)]))
        d0 = pdist(p0).mean(); d01 = pdist(np.vstack([p0, p1])).mean()
        res[f] = dict(n=len(rows), SAM=float(np.mean([float(m['sam_deg']) for m in rows])), dmu=float(np.mean(dmu)), dC=float(np.mean(dC)),
                      W=W, Div=float(100.0 * (d01 - d0) / d0))
        print(f, res[f], flush=True)
    with open(os.path.join(a.aug, 'table1_real.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['family', 'n', 'SAM_deg', 'dmu_pct', 'dC', 'W', 'Div_gain_pct'])
        for f, r in res.items(): w.writerow([f, r['n'], round(r['SAM'], 4), round(r['dmu'], 4), round(r['dC'], 4), round(r['W'], 4), round(r['Div'], 2)])
    print('\nLaTeX rows for Table 1:')
    for f, r in res.items():
        print('%s & %.2f & %.1f & %.2f & %.2f & %+.0f \\\\' % (f.capitalize(), r['SAM'], r['dmu'], r['dC'], r['W'], r['Div']))

if __name__ == '__main__':
    main()
