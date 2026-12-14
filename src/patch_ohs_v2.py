#!/usr/bin/env python3
"""patch_ohs_v2.py - build a patch index, scene-level split and band statistics for OHS ENVI scenes.

No patch pixels are copied: patches are described by (scene, row, col) and read on demand from the
memory-mapped .dat files (see load_patch at the bottom).  Assumes the header seen on the OHS data:
uint16 (ENVI data type 12), BSQ, little-endian, header offset 0, nodata = 0.

Usage:
  python3 -I patch_ohs_v2.py --data /workspace/data/ohs_unlabeled --out /workspace/data/ohs_index \
      --patch 256 --stride 256 --min-valid 0.95 --val-frac 0.2 --seed 0 --group-split 1
"""
import argparse, csv, glob, json, os, random, re
import numpy as np

def parse_hdr(path):
    t = open(path, errors='ignore').read()
    def g(k):
        m = re.search(r'^\s*' + re.escape(k) + r'\s*=\s*(.+)$', t, re.M | re.I)
        return m.group(1).strip() if m else None
    h = dict(samples=int(g('samples')), lines=int(g('lines')), bands=int(g('bands')),
             dtype=int(g('data type')), interleave=(g('interleave') or '').lower(),
             byteorder=int(g('byte order') or 0), offset=int(g('header offset') or 0))
    m = re.search(r'wavelength\s*=\s*\{([^}]*)\}', t, re.I | re.S)
    h['wavelength'] = [float(x) for x in m.group(1).replace('\n', ' ').split(',') if x.strip()] if m else []
    return h

def open_scene(dat, h):
    if not (h['dtype'] == 12 and h['interleave'] == 'bsq' and h['byteorder'] == 0 and h['offset'] == 0):
        raise ValueError('unsupported ENVI layout: %s' % h)
    return np.memmap(dat, dtype='<u2', mode='r', shape=(h['bands'], h['lines'], h['samples']))

def load_patch(data_dir, scene, r, c, patch=256):
    """Return a (bands, patch, patch) uint16 array for one indexed patch."""
    h = parse_hdr(os.path.join(data_dir, scene + '.hdr'))
    a = open_scene(os.path.join(data_dir, scene + '.dat'), h)
    return np.array(a[:, r:r + patch, c:c + patch])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--patch', type=int, default=256); ap.add_argument('--stride', type=int, default=256)
    ap.add_argument('--min-valid', type=float, default=0.95)
    ap.add_argument('--val-frac', type=float, default=0.2); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-scenes', type=int, default=0)
    ap.add_argument('--group-split', type=int, default=1, help='1 = keep scenes of one acquisition together (default)')
    ap.add_argument('--sample-step', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P, S = a.patch, a.stride

    scenes, skipped = [], []
    for hdr in sorted(glob.glob(os.path.join(a.data, '*.hdr'))):
        stem = os.path.basename(hdr)[:-4]; dat = os.path.join(a.data, stem + '.dat')
        if not os.path.exists(dat): skipped.append((stem, 'no .dat')); continue
        h = parse_hdr(hdr); need = 2 * h['bands'] * h['lines'] * h['samples']
        if os.path.getsize(dat) != need: skipped.append((stem, 'incomplete download (size)')); continue
        ck = dat + '.chunks'            # dl_par_v3.py preallocates files, so also require every chunk to be marked done
        if os.path.exists(ck):
            done = len(set(open(ck).read().split())); want = -(-need // (4 * 1024 * 1024))
            if done < want: skipped.append((stem, 'download in progress %d/%d chunks' % (done, want))); continue
        scenes.append((stem, h, dat))
    if a.max_scenes: scenes = scenes[:a.max_scenes]
    print('complete scenes:', len(scenes), '| skipped:', skipped)
    if not scenes: raise SystemExit('no complete scenes found')

    names = [s[0] for s in scenes]; rng = random.Random(a.seed)
    n_val = max(1, round(a.val_frac * len(names))) if len(names) >= 2 else 0
    # v2: scenes of one acquisition (e.g. HAM2_20190125220146_0011..0014) are neighbouring strips of one flight,
    # so they are kept on the same side of the split to avoid near-duplicate leakage.
    gid = (lambda n: '_'.join(n.split('_')[:2])) if a.group_split else (lambda n: n)
    groups = {}
    for n in names: groups.setdefault(gid(n), []).append(n)
    gorder = sorted(groups); rng.shuffle(gorder); val_names = []
    for g in gorder:
        if len(val_names) >= n_val: break
        val_names += groups[g]
    split = {'val': sorted(val_names), 'train': sorted(set(names) - set(val_names))}
    print('groups: %d | val groups: %s' % (len(groups), sorted({gid(n) for n in val_names})))
    where = {n: ('val' if n in split['val'] else 'train') for n in names}
    json.dump({'seed': a.seed, 'patch': P, 'stride': S, 'min_valid': a.min_valid, **split},
              open(os.path.join(a.out, 'split.json'), 'w'), indent=1)

    rows_out, summ, samples = [], [], []
    for stem, h, dat in scenes:
        arr = open_scene(dat, h); B, L, W = arr.shape
        mask = (arr[0] > 0) & (arr[B // 2] > 0) & (arr[B - 1] > 0)      # nodata = 0 in all bands (assumed)
        ii = np.zeros((L + 1, W + 1), np.int64); ii[1:, 1:] = mask.cumsum(0).cumsum(1)
        kept = total = 0
        for r in range(0, L - P + 1, S):
            for c in range(0, W - P + 1, S):
                total += 1
                vf = (ii[r + P, c + P] - ii[r, c + P] - ii[r + P, c] + ii[r, c]) / float(P * P)
                if vf >= a.min_valid:
                    rows_out.append((stem, where[stem], r, c, round(float(vf), 4))); kept += 1
        st = a.sample_step; sub = np.asarray(arr[:, ::st, ::st]); m = mask[::st, ::st]
        vals = sub[:, m]                                               # (bands, n_valid)
        if vals.shape[1]: samples.append(vals[:, ::max(1, vals.shape[1] // 60000)].astype(np.float32))
        summ.append((stem, where[stem], L, W, round(float(mask.mean()), 4), kept, total))
        print('%s: valid=%.3f patches kept %d/%d (%s)' % (stem, mask.mean(), kept, total, where[stem]), flush=True)

    with open(os.path.join(a.out, 'patch_index.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['scene', 'split', 'row', 'col', 'valid_frac']); w.writerows(rows_out)
    with open(os.path.join(a.out, 'scene_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['scene', 'split', 'lines', 'samples', 'valid_frac', 'patches_kept', 'patches_total']); w.writerows(summ)
    if samples:
        X = np.concatenate(samples, axis=1)
        stats = {'n_samples': int(X.shape[1]), 'note': 'sampled valid pixels; check value range to decide radiance vs reflectance*10000',
                 'global_min': float(X.min()), 'global_max': float(X.max()),
                 'mean': X.mean(1).tolist(), 'std': X.std(1).tolist(),
                 'p1': np.percentile(X, 1, axis=1).tolist(), 'p99': np.percentile(X, 99, axis=1).tolist(),
                 'wavelength': scenes[0][1]['wavelength']}
        json.dump(stats, open(os.path.join(a.out, 'band_stats.json'), 'w'), indent=1)
        print('value range (sampled): %.1f .. %.1f ; band-0 mean %.1f ; band-31 mean %.1f' % (X.min(), X.max(), X.mean(1)[0], X.mean(1)[-1]))
    ntr = sum(1 for r in rows_out if r[1] == 'train'); nva = len(rows_out) - ntr
    print('patch index: %d patches (train %d, val %d) -> %s' % (len(rows_out), ntr, nva, a.out))

if __name__ == '__main__':
    main()
