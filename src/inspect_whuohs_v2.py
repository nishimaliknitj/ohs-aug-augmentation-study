#!/usr/bin/env python3
"""inspect_whuohs_v2.py - look inside the downloaded WHU-OHS zips WITHOUT extracting them.

Prints, for every zip that is complete: number of members, file types, first names.
Then reads one image and one label: shape, dtype, value range, per-band means, georeference tags, class ids and counts.
If --band-stats is given (band_stats.json written by patch_ohs_v2.py) it compares the WHU-OHS band means (after /10000)
with the unlabeled OHS band means (/10000) so we can see whether both datasets share the same value scale.
Zips that are still downloading are reported and skipped.

Usage: python3 -I inspect_whuohs_v2.py --dir /workspace/data/whu_ohs --band-stats /workspace/data/ohs_index_v2/band_stats.json
"""
import argparse, collections, io, json, os, sys, zipfile
import numpy as np
import tifffile

def read_member(z, name):
    with z.open(name) as f: return tifffile.imread(io.BytesIO(f.read()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--band-stats', default='')
    ap.add_argument('--n-labels', type=int, default=1000); ap.add_argument('--n-images', type=int, default=30)
    a = ap.parse_args(); zips = {}
    for fn in sorted(os.listdir(a.dir)):
        if not fn.endswith('.zip'): continue
        try:
            z = zipfile.ZipFile(os.path.join(a.dir, fn)); names = [n for n in z.namelist() if not n.endswith('/')]
            ext = collections.Counter(os.path.splitext(n)[1].lower() for n in names); zips[fn] = (z, names)
            print('%-18s OK  %5d files %s | e.g. %s' % (fn, len(names), dict(ext), names[:2]))
        except Exception as e:
            print('%-18s skipped (%s: likely still downloading)' % (fn, type(e).__name__))
    imgs = [(f, n) for f, (z, ns) in zips.items() if 'label' not in f for n in ns if n.lower().endswith(('.tif', '.tiff'))]
    labs = [(f, n) for f, (z, ns) in zips.items() if 'label' in f for n in ns if n.lower().endswith(('.tif', '.tiff', '.png'))]
    if imgs:
        f, n = imgs[0]; z = zips[f][0]
        with z.open(n) as fh: raw = fh.read()
        with tifffile.TiffFile(io.BytesIO(raw)) as tf:
            x = tf.asarray(); tags = {t.name: str(t.value)[:80] for t in tf.pages[0].tags.values() if 'Geo' in t.name or 'Model' in t.name}
        print('\nimage %s/%s: shape %s dtype %s min %.4g max %.4g' % (f, n, x.shape, x.dtype, float(x.min()), float(x.max())))
        print('georeference tags:', tags if tags else 'none found')
        ax = int(np.argmin(x.shape)) if x.ndim == 3 else 0; xb = np.moveaxis(x, ax, 0).astype(np.float64)
        m = xb.reshape(xb.shape[0], -1).mean(1)
        print('bands:', xb.shape[0], '| band means (first, mid, last): %.1f %.1f %.1f' % (m[0], m[len(m) // 2], m[-1]))
        if a.band_stats and os.path.exists(a.band_stats):
            o = np.array(json.load(open(a.band_stats))['mean']) / 1e4
            w = m / 1e4 if x.dtype.kind in 'iu' and m.max() > 2 else m
            if len(o) == len(w):
                print('band | OHS unlabeled mean(/1e4) | WHU-OHS mean (/1e4 if integer) | ratio')
                for b in (0, 4, 8, 13, 17, 22, 26, 31): print('%4d | %.4f | %.4f | %.2f' % (b + 1, o[b], w[b], w[b] / o[b]))
            else: print('band count differs: OHS %d vs WHU %d' % (len(o), len(w)))
    if imgs:   # v2: is the WHU-OHS scaling a global z-score? aggregate per-band mean/std over several images (values / 10000)
        z = zips[imgs[0][0]][0]; sel = [n for f, n in imgs if f == imgs[0][0]][:a.n_images]; S = np.zeros(32); S2 = np.zeros(32); N = 0; im_means = []
        for n in sel:
            v = read_member(z, n).astype(np.float64) / 1e4; v = v.reshape(-1, v.shape[-1]) if v.shape[-1] == 32 else np.moveaxis(v, 0, -1).reshape(-1, 32)
            S += v.sum(0); S2 += (v ** 2).sum(0); N += len(v); im_means.append(v.mean(0))
        mu = S / N; sd = np.sqrt(S2 / N - mu ** 2); im_means = np.array(im_means)
        print('\nWHU-OHS statistics over %d images (values/1e4): band | mean | std | spread of per-image means' % len(sel))
        for b in (0, 4, 8, 13, 17, 22, 26, 31): print('%4d | %+.3f | %.3f | %.3f' % (b + 1, mu[b], sd[b], im_means[:, b].std()))
        print('If mean is about 0 and std about 1 for every band, the data is globally z-scored.')
    if labs:
        cnt = collections.Counter(); 
        for f, n in labs[:a.n_labels]:
            y = read_member(zips[f][0], n) if n.lower().endswith(('.tif', '.tiff')) else np.array(__import__('PIL.Image', fromlist=['x']).open(io.BytesIO(zips[f][0].read(n))))
            u, c = np.unique(y, return_counts=True); cnt.update(dict(zip(u.tolist(), c.tolist())))
        print('\nlabels read: %d | label dtype %s shape %s' % (min(a.n_labels, len(labs)), y.dtype, y.shape))
        tot = sum(cnt.values()); print('class id: pixel share % (all read labels)')
        for k in sorted(cnt): print('  %3d: %6.2f%%' % (k, 100 * cnt[k] / tot))

if __name__ == '__main__':
    main()
