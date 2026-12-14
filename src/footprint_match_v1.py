#!/usr/bin/env python3
"""footprint_match_v1.py - content-based overlap check between WHU-OHS test tiles and the 25 unlabeled OHS scenes.

WHU-OHS tifs carry no georeference, so overlap is tested from the image content: a WHU tile (mean of NIR bands, block-averaged by --factor)
is searched inside every scene (same bands, same factor) by normalised cross-correlation (NCC) over a small range of rotation angles (the scenes are
not orthorectified, the tiles are). NCC ignores gain and offset, so reflectance vs radiance does not matter. For every tile and scene the best
NCC peak, the best second peak outside a 12-pixel neighbourhood, the angle and the position are written to the csv.
Interpretation: a true overlap gives one sharp, high peak; unrelated scenes give low peaks (calibrate with the far scenes in the same csv).
Read-only: nothing in the data folders is changed.
Usage: python3 -I footprint_match_v1.py --data /workspace/data/ohs_unlabeled --whu /workspace/data/whu_ohs/extracted --out /workspace/data/ohs_index_v2/overlap_match.csv
"""
import argparse, csv, glob, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.signal import fftconvolve
from scipy.ndimage import rotate
for p in ('/workspace/data/ohs_unlabeled', '/workspace/data/objective_1/code', os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, p)

def block_mean(a, f):
    h, w = a.shape; return a[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean((1, 3))

def ncc_map(img, t):
    h, w = t.shape; n = h * w; t0 = (t - t.mean()).astype(np.float32); vt = float((t0 ** 2).sum())
    if vt < 1e-6: return None
    img = (img - img.mean()).astype(np.float32); num = fftconvolve(img, t0[::-1, ::-1], mode='valid')
    c1 = np.pad(img.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1); c2 = np.pad(img.astype(np.float64) ** 2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ws = lambda c: c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
    var = ws(c2) - ws(c1) ** 2 / n; ok = var > 0.05 * np.median(var)      # scale-free: drops flat or no-data windows of this scene
    out = np.where(ok, num / np.sqrt(vt * np.maximum(var, 1e-9)), 0.0); return np.clip(out, -1, 1)

def peaks(m, excl=12):
    i = np.unravel_index(np.argmax(m), m.shape); p1 = float(m[i]); m2 = m.copy()
    m2[max(0, i[0] - excl):i[0] + excl + 1, max(0, i[1] - excl):i[1] + excl + 1] = -1
    return p1, float(m2.max()), i

def best_over_angles(scene_rots, t):
    best = (-2, 0, 0, None, None)
    for ang, img in scene_rots:
        m = ncc_map(img, t)
        if m is None: return None
        p1, p2, i = peaks(m)
        if p1 > best[0]: best = (p1, p2, ang, i[0], i[1])
    return best

def scene_coarse(dat, hdr, bands, f):
    from patch_ohs_v2 import parse_hdr, open_scene
    h = parse_hdr(hdr); a = open_scene(dat, h); acc = 0; val = None
    for b in bands:
        x = np.asarray(a[b], dtype=np.float32); acc = acc + x
        val = (x > 0) if val is None else (val & (x > 0))
    img = acc / len(bands); num = block_mean(img * val, f); den = block_mean(val.astype(np.float32), f)
    out = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan); fill = np.nanmean(out); return np.where(np.isnan(out), fill, out)

G = {}
def work(name):
    S = scene_coarse(os.path.join(G['data'], name + '.dat'), os.path.join(G['data'], name + '.hdr'), G['bands'], G['f'])
    rots = [(a, rotate(S, a, reshape=False, order=1, mode='nearest') if a else S) for a in G['angles']]; res = []
    for tn, t in G['tiles']:
        b = best_over_angles(rots, t); res.append([tn, name] + (['', '', '', '', ''] if b is None else [round(b[0], 4), round(b[1], 4), b[2], b[3], b[4]]))
    return res

def load_tiles(whu, n, f, bands, seed):
    from ohs_data_v2 import index_tifs, read_image
    idx = index_tifs([os.path.join(whu, 'ts_image')]); names = sorted(idx); rng = np.random.default_rng(seed); cand = []
    for k in rng.permutation(len(names))[:min(len(names), 4 * n)]:
        t = block_mean(read_image(idx[names[k]])[:, :, bands].mean(-1), f).astype(np.float32)
        cand.append((names[k], t, float(np.abs(np.diff(t, axis=0)).mean() + np.abs(np.diff(t, axis=1)).mean())))
    cut = np.percentile([c[2] for c in cand], 25)          # drop the flattest quarter (water, bare plains): NCC is meaningless there
    return [(nm, t) for nm, t, g in cand if g >= cut][:n]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--whu', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n-tiles', type=int, default=150); ap.add_argument('--factor', type=int, default=4); ap.add_argument('--bands', default='18-28')
    ap.add_argument('--angles', default='-15,15,3'); ap.add_argument('--workers', type=int, default=24); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); lo, hi = [int(v) for v in a.bands.split('-')]; bands = list(range(lo, hi + 1)); s, e, st = [int(v) for v in a.angles.split(',')]
    G.update(data=a.data, bands=bands, f=a.factor, angles=list(range(s, e + 1, st)), tiles=load_tiles(a.whu, a.n_tiles, a.factor, bands, a.seed))
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.data, '*.hdr')))
    print('tiles %d | scenes %d | angles %s | workers %d' % (len(G['tiles']), len(names), G['angles'], a.workers), flush=True); t0 = time.time()
    with Pool(min(a.workers, len(names))) as pool: parts = pool.map(work, names, chunksize=1)
    rows = [r for p in parts for r in p]
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['tile', 'scene', 'peak', 'second', 'angle', 'row', 'col']); w.writerows(rows)
    print('done in %.0f s -> %s' % (time.time() - t0, a.out))

if __name__ == '__main__':
    main()
