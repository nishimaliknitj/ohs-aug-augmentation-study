#!/usr/bin/env python3
"""size_test_v1.py - how small can the augmented patches get? Read-only; uses 40 patches of one family.
Usage: python3 -I size_test_v1.py [npy_path]"""
import sys, zlib, numpy as np
P = sys.argv[1] if len(sys.argv) > 1 else '/workspace/data/ohs_aug_pilot_v2/noise.npy'
a = np.load(P, mmap_mode='r')[:40].astype(np.uint16)              # (n,32,256,256)
n = a.shape[0]; raw = a.nbytes
def z(b): return len(zlib.compress(b, 6))
res = []
res.append(('raw uint16', raw))
res.append(('zlib on raw', z(a.tobytes())))
res.append(('zlib, byte-split', z((a & 255).astype(np.uint8).tobytes() + (a >> 8).astype(np.uint8).tobytes())))
d = a.astype(np.int32); d[:, 1:] = d[:, 1:] - d[:, :-1]            # difference between neighbouring bands
zz = ((d << 1) ^ (d >> 31)).astype(np.uint32)
res.append(('zlib, band-difference + byte-split', sum(z(((zz >> s) & 255).astype(np.uint8).tobytes()) for s in (0, 8, 16))))
print('file:', P, '| patches:', n, '| raw %.0f MB' % (raw / 1e6))
print('%-38s %8s %6s' % ('method (lossless)', 'MB', 'x'))
for k, v in res: print('%-38s %8.0f %5.1fx' % (k, v / 1e6, raw / v))
# lossy: PCA over bands, then 8-bit per component
rng = np.random.default_rng(0)
X = a.transpose(0, 2, 3, 1).reshape(-1, 32)
S = X[rng.choice(len(X), 200000, replace=False)].astype(np.float64)
mu = S.mean(0); U, s, Vt = np.linalg.svd(S - mu, full_matrices=False)
print(); print('%-38s %6s %8s %8s' % ('lossy: PCA + uint8 per component', 'x', 'RMSE %', 'SAM deg'))
T = X[rng.choice(len(X), 100000, replace=False)].astype(np.float64)
for k in (4, 8, 12, 16):
    C = (T - mu) @ Vt[:k].T
    lo, hi = np.percentile(C, 0.1, 0), np.percentile(C, 99.9, 0)
    q = np.round((np.clip(C, lo, hi) - lo) / (hi - lo) * 255)
    R = (q / 255 * (hi - lo) + lo) @ Vt[:k] + mu
    rmse = 100 * np.sqrt(((R - T) ** 2).mean()) / T.std()
    cos = (R * T).sum(1) / (np.linalg.norm(R, axis=1) * np.linalg.norm(T, axis=1) + 1e-9)
    sam = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()
    print('%-38s %5.1fx %8.2f %8.2f' % ('%d components (uint8)' % k, 64 / k, rmse, sam))
print(); print('Recipe only (source scene, row, col, family, params, seed): ~170 bytes per patch -> 35,005 patches = %.0f MB' % (35005 * 170 / 1e6))
