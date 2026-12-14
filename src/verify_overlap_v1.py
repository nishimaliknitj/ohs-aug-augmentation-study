#!/usr/bin/env python3
"""verify_overlap_v1.py - independent re-check of the candidate overlaps from footprint_match_v1.py.

The first pass matched WHU-OHS test tiles to unlabeled OHS scenes with NIR bands 18-28 at 4x block averaging. A true overlap must also match
(a) in different bands (visible, 4-10), (b) at finer resolution (2x block averaging), and (c) at the position predicted by the first pass.
For every candidate (peak >= 0.40 and peak - second >= 0.08) this script repeats the match with bands 4-10 at factor 2, at the same rotation angle,
and writes the new peak, the new second peak, and the distance between the new position and the predicted one (in factor-2 pixels).
Read-only. Serial. Usage:
  python3 -I verify_overlap_v1.py --data /workspace/data/ohs_unlabeled --whu /workspace/data/whu_ohs/extracted \
      --csv /workspace/data/ohs_index_v2/overlap_match.csv --out /workspace/data/ohs_index_v2/overlap_verify.csv
Decision rule (my pick, not a standard): confirmed if new peak >= 0.40, new peak - new second >= 0.08 and position error <= 8 px.
"""
import argparse, csv, os, sys
import numpy as np
from scipy.ndimage import rotate
sys.path.insert(0, '/workspace/data/ohs_unlabeled')
import footprint_match_v1 as fm


def confirm(S, t, ang, row, col, ratio=2):
    """S: coarse scene (factor 2), t: coarse tile (factor 2), ang/row/col from the first pass (factor 4); ratio = 4/2."""
    img = rotate(S, ang, reshape=False, order=1, mode='nearest') if ang else S
    m = fm.ncc_map(img, t)
    if m is None: return None
    p1, p2, i = fm.peaks(m)
    err = float(np.hypot(i[0] - row * ratio, i[1] - col * ratio))
    return p1, p2, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--whu', required=True); ap.add_argument('--csv', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--bands', default='4-10'); ap.add_argument('--factor', type=int, default=2)
    ap.add_argument('--min-peak', type=float, default=0.40); ap.add_argument('--min-margin', type=float, default=0.08)
    a = ap.parse_args(); lo, hi = [int(v) for v in a.bands.split('-')]; bands = list(range(lo, hi + 1))
    best = {}
    with open(a.csv) as fh:
        for r in csv.DictReader(fh):
            if r['peak'] == '': continue
            p, s = float(r['peak']), float(r['second'])
            if r['tile'] not in best or p > best[r['tile']][0]:
                best[r['tile']] = (p, s, r['scene'], int(float(r['angle'])), int(r['row']), int(r['col']))
    cands = sorted(((t, v) for t, v in best.items() if v[0] >= a.min_peak and v[0] - v[1] >= a.min_margin), key=lambda x: (x[1][2], x[0]))   # grouped by scene: each scene is read once
    print('candidates to verify: %d' % len(cands), flush=True)
    from ohs_data_v2 import index_tifs, read_image
    idx = index_tifs([os.path.join(a.whu, 'ts_image')])
    ratio = 4 // a.factor; scenes = {}; rows = []
    for t, (p, s, sc, ang, r0, c0) in cands:
        if sc not in scenes:
            scenes = {sc: fm.scene_coarse(os.path.join(a.data, sc + '.dat'), os.path.join(a.data, sc + '.hdr'), bands, a.factor)}   # keep one scene in memory
        tile = fm.block_mean(read_image(idx[t])[:, :, bands].mean(-1), a.factor).astype(np.float32)
        res = confirm(scenes[sc], tile, ang, r0, c0, ratio)
        if res is None: rows.append([t, sc, p, s, ang, '', '', '', 'flat']); continue
        p1, p2, err = res
        ok = p1 >= 0.40 and p1 - p2 >= 0.08 and err <= 8
        rows.append([t, sc, round(p, 3), round(s, 3), ang, round(p1, 3), round(p2, 3), round(err, 1), 'confirmed' if ok else 'not confirmed'])
        print('%-9s %-44s pass1 %.2f | pass2 peak %.2f second %.2f pos err %5.1f px -> %s' % (t, sc[:44], p, p1, p2, err, rows[-1][-1]), flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['tile', 'scene', 'peak1', 'second1', 'angle', 'peak2', 'second2', 'pos_err_px', 'verdict']); w.writerows(rows)
    n = sum(r[-1] == 'confirmed' for r in rows)
    print('confirmed %d of %d candidates (%d candidate tiles of %d first-pass tiles)' % (n, len(rows), len(rows), len(best)))


if __name__ == '__main__':
    main()
