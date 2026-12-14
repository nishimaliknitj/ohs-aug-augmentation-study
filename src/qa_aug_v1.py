#!/usr/bin/env python3
"""qa_aug_v1.py - quality check of augmented patches before any release, plus the qualitative figure for the report.

Checks per family (on up to --n-check patches): shape/dtype, NaN/overflow, value range vs source, share of zero pixels vs source,
exact copies of the source (wasted duplicates), bands that are entirely zero, mean absolute band-mean shift.
Writes <aug>/qa_report.txt and <aug>/fig_aug_qual.png (original and every family for --n-show patches, true-colour bands 14/7/2).
Usage: python3 -I qa_aug_v1.py --data /workspace/data/ohs_unlabeled --aug /workspace/data/ohs_aug_pilot
"""
import argparse, csv, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_ohs_v2 import parse_hdr, open_scene

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--aug', required=True)
    ap.add_argument('--n-check', type=int, default=300); ap.add_argument('--n-show', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); cfg = json.load(open(os.path.join(a.aug, 'aug_config.json'))); P = cfg['patch']
    meta = list(csv.DictReader(open(os.path.join(a.aug, 'aug_meta.csv')))); cache = {}
    def src(m):
        s = m['scene']
        if s not in cache: cache[s] = open_scene(os.path.join(a.data, s + '.dat'), parse_hdr(os.path.join(a.data, s + '.hdr')))
        return np.array(cache[s][:, int(m['row']):int(m['row']) + P, int(m['col']):int(m['col']) + P])
    lines = []; log = lambda t: (print(t), lines.append(t))
    log('augmented set: %s | patches %d | patch %d | bands %d' % (a.aug, cfg['n'], P, cfg['bands']))
    bad_total = 0
    for f in cfg['families']:
        arr = np.load(os.path.join(a.aug, f + '.npy'), mmap_mode='r')
        rows = [m for m in meta if m['family'] == f]
        idx = sorted(np.random.default_rng(a.seed).choice(len(rows), min(a.n_check, len(rows)), replace=False))
        dup = zero_bands = 0; zs, zo, shift, lo, hi, sat = [], [], [], [], [], 0
        for i in idx:
            m = rows[i]; y = np.array(arr[int(m['k'])]); x = src(m)
            dup += int(y.shape == x.shape and np.array_equal(y, x))
            zero_bands += int((y.reshape(y.shape[0], -1).max(1) == 0).sum() - (x.reshape(x.shape[0], -1).max(1) == 0).sum())
            zs.append((y == 0).mean()); zo.append((x == 0).mean()); lo.append(int(y.min())); hi.append(int(y.max())); sat += int((y == 65535).sum())
            mx = x.reshape(x.shape[0], -1).mean(1); my = y.reshape(y.shape[0], -1).mean(1); ok = mx > 0
            shift.append(100 * np.mean(np.abs(my[ok] - mx[ok]) / mx[ok]))
        issues = []
        if arr.dtype != np.dtype('<u2') or arr.shape[1:] != (cfg['bands'], P, P): issues.append('wrong dtype/shape')
        if dup: issues.append('%d exact copies of the source (%.1f%%)' % (dup, 100 * dup / len(idx)))
        if zero_bands: issues.append('%d extra all-zero bands (look like nodata)' % zero_bands)
        if np.mean(zs) > np.mean(zo) + 0.01: issues.append('zero pixels rise from %.2f%% to %.2f%%' % (100 * np.mean(zo), 100 * np.mean(zs)))
        if sat: issues.append('%d saturated pixels (65535)' % sat)
        bad_total += len(issues)
        log('%-9s checked %3d | range %d..%d | zeros %.2f%% (src %.2f%%) | band-mean shift %.1f%% | %s' %
            (f, len(idx), min(lo), max(hi), 100 * np.mean(zs), 100 * np.mean(zo), np.mean(shift), '; '.join(issues) if issues else 'no issue found'))
    log('total issues flagged: %d' % bad_total)
    open(os.path.join(a.aug, 'qa_report.txt'), 'w').write('\n'.join(lines) + '\n')
    # qualitative figure
    fams = cfg['families']; base = [m for m in meta if m['family'] == fams[0]]
    pick = sorted(np.random.default_rng(a.seed + 1).choice(len(base), min(a.n_show, len(base)), replace=False))
    fig, axs = plt.subplots(len(pick), 1 + len(fams), figsize=(2.1 * (1 + len(fams)), 2.2 * len(pick)), squeeze=False)
    for r, i in enumerate(pick):
        x = src(base[i]); ims = [x] + [np.array(np.load(os.path.join(a.aug, f + '.npy'), mmap_mode='r')[int(base[i]['k'])]) for f in fams]
        v = x[(13, 6, 1), :, :][x[(13, 6, 1), :, :] > 0]; lo_, hi_ = np.percentile(v, (2, 98))
        for c, im in enumerate(ims):
            rgb = np.clip((np.stack([im[13], im[6], im[1]], -1).astype(np.float32) - lo_) / max(hi_ - lo_, 1), 0, 1)
            axs[r, c].imshow(rgb, interpolation='nearest'); axs[r, c].axis('off')
            if r == 0: axs[r, c].set_title(['original'] + fams if False else (['original'] + fams)[c], fontsize=8)
    fig.suptitle('Original and augmented versions (true-colour preview; all 32 bands are kept)', fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.aug, 'fig_aug_qual.png'), dpi=300); print('wrote qa_report.txt and fig_aug_qual.png')

if __name__ == '__main__':
    main()
