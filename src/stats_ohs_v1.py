#!/usr/bin/env python3
"""stats_ohs_v1.py - statistical analysis of the unlabeled OHS patches (numpy/scipy/matplotlib only, no GPU).

Samples pixels from patches listed in patch_index.csv (stratified over scenes) and writes figures + numbers:
  stat_bands.png      band mean +/- std with 1-99 percentile range
  stat_corr.png       band-to-band correlation matrix
  stat_pca.png        PCA explained variance of the 32 bands (how many dimensions carry the information)
  stat_scenes.png     per-scene brightness and valid share, coloured by split
  stat_split.png      train vs val: relative mean difference per band and two-sample KS statistic per band
  stat_patches.png    patch-level brightness and texture (std) histograms
  stats_summary.json  all numbers used in the figures
Usage: python3 -I stats_ohs_v1.py --data /workspace/data/ohs_unlabeled --index /workspace/data/ohs_index_v2 --out /workspace/data/ohs_figs --n-patches 800
"""
import argparse, csv, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_ohs_v2 import load_patch

def sample_pixels(data, rows, n_patches, px_per_patch, seed):
    rng = np.random.default_rng(seed); pick = rng.permutation(len(rows))[:n_patches]; X = []; S = []; meta = []
    for i in pick:
        scene, split, r, c, vf = rows[i]; p = load_patch(data, scene, int(r), int(c)).astype(np.float32)   # (B,P,P)
        B = p.shape[0]; flat = p.reshape(B, -1); ok = np.flatnonzero((flat > 0).any(0))
        if len(ok) < 100: continue
        k = rng.choice(ok, size=min(px_per_patch, len(ok)), replace=False); X.append(flat[:, k]); S += [split] * len(k)
        v = flat[:, ok]; meta.append((scene, split, float(v.mean()), float(v.mean(0).std()), float(v.std(1).mean())))
    return np.concatenate(X, axis=1), np.array(S), meta

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--index', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n-patches', type=int, default=800); ap.add_argument('--px', type=int, default=400); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.reader(open(os.path.join(a.index, 'patch_index.csv')))][1:]
    summ = [r for r in csv.reader(open(os.path.join(a.index, 'scene_summary.csv')))][1:]
    bs = json.load(open(os.path.join(a.index, 'band_stats.json'))); wl = np.array(bs['wavelength'], float)
    X, S, meta = sample_pixels(a.data, rows, a.n_patches, a.px, a.seed); B, N = X.shape; out = {'n_pixels': int(N), 'n_patches_used': len(meta)}
    print('sampled %d pixels from %d patches' % (N, len(meta)), flush=True)
    mu = X.mean(1); sd = X.std(1); p1 = np.percentile(X, 1, axis=1); p99 = np.percentile(X, 99, axis=1)
    out.update(band_mean=mu.tolist(), band_std=sd.tolist(), wavelength=wl.tolist(), global_min=float(X.min()), global_max=float(X.max()))
    # 1 band statistics
    f, ax = plt.subplots(figsize=(8, 4)); ax.fill_between(wl, p1, p99, alpha=.25, label='1-99 percentile'); ax.plot(wl, mu, 'o-', ms=3, label='mean'); ax.fill_between(wl, mu - sd, mu + sd, alpha=.35, label='mean $\\pm$ std')
    ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Pixel value'); ax.set_title('Band statistics over %d sampled pixels\n(%d patches, 25 scenes)' % (N, len(meta))); ax.legend(); ax.grid(alpha=.3); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_bands.png'), dpi=300); plt.close(f)
    # 2 correlation
    C = np.corrcoef(X); adj = np.array([C[i, i + 1] for i in range(B - 1)]); out.update(adjacent_corr_mean=float(adj.mean()), adjacent_corr_min=float(adj.min()), corr_min=float(C.min()))
    f, ax = plt.subplots(figsize=(5.5, 4.8)); im = ax.imshow(C, vmin=C.min(), vmax=1, cmap='viridis', extent=[wl[0], wl[-1], wl[-1], wl[0]]); ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Wavelength (nm)')
    ax.set_title('Band-to-band correlation\n(mean adjacent r = %.3f, lowest r = %.2f)' % (adj.mean(), C.min())); f.colorbar(im, ax=ax, label='Pearson r'); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_corr.png'), dpi=300); plt.close(f)
    # 3 PCA
    Z = (X - mu[:, None]); ev = np.linalg.eigvalsh(Z @ Z.T / N)[::-1]; ev = np.maximum(ev, 0); fr = ev / ev.sum(); cum = np.cumsum(fr)
    n90 = int(np.searchsorted(cum, .90) + 1); n99 = int(np.searchsorted(cum, .99) + 1); out.update(pca_explained=fr.tolist(), pca_components_90=n90, pca_components_99=n99)
    f, ax = plt.subplots(figsize=(6, 3.8)); ax.bar(range(1, B + 1), fr * 100, alpha=.6, label='per component'); ax.plot(range(1, B + 1), cum * 100, 'o-', ms=3, c='C1', label='cumulative')
    ax.axhline(99, ls=':', c='gray'); ax.set_xlabel('Principal component'); ax.set_ylabel('Explained variance (%)'); ax.set_title('PCA of the 32 bands: %d components for 90%%, %d for 99%% of the variance' % (n90, n99), fontsize=10); ax.legend(); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_pca.png'), dpi=300); plt.close(f)
    # 4 scenes
    sc = [s[0] for s in summ]; vf = [float(s[4]) for s in summ]; sp = [s[1] for s in summ]; bright = {}
    for m in meta: bright.setdefault(m[0], []).append(m[2])
    bm = [float(np.mean(bright[s])) if s in bright else np.nan for s in sc]; col = ['C0' if s == 'train' else 'C3' for s in sp]; short = [s.split('_')[1] if '_' in s else s[:8] for s in sc]
    f, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True); a1.bar(range(len(sc)), bm, color=col); a1.set_ylabel('Mean pixel value'); a1.set_title('Per-scene brightness (blue = train, red = val)')
    a2.bar(range(len(sc)), np.array(vf) * 100, color=col); a2.set_ylabel('Valid pixels (%)'); a2.set_xticks(range(len(sc))); a2.set_xticklabels(short, rotation=90, fontsize=7); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_scenes.png'), dpi=300); plt.close(f)
    out['scenes'] = [{'scene': s, 'split': p, 'valid_frac': v, 'mean_value': b} for s, p, v, b in zip(sc, sp, vf, bm)]
    # 5 train vs val
    from scipy.stats import ks_2samp
    tr = X[:, S == 'train']; va = X[:, S == 'val']; rel = (va.mean(1) - tr.mean(1)) / tr.mean(1) * 100; ks = np.array([ks_2samp(tr[b, :20000], va[b, :20000]).statistic for b in range(B)])
    out.update(split_rel_mean_diff_pct=rel.tolist(), split_ks=ks.tolist(), n_train_px=int(tr.shape[1]), n_val_px=int(va.shape[1]))
    f, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6)); a1.bar(wl, rel, width=9); a1.set_xlabel('Wavelength (nm)'); a1.set_ylabel('(val - train) / train (%)'); a1.set_title('Mean shift between val and train scenes')
    a2.bar(wl, ks, width=9, color='C1'); a2.set_xlabel('Wavelength (nm)'); a2.set_ylabel('KS statistic'); a2.set_title('Distribution distance per band'); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_split.png'), dpi=300); plt.close(f)
    # 6 patches
    pm = np.array([m[2] for m in meta]); pt = np.array([m[4] for m in meta]); ps = np.array([m[1] for m in meta])
    f, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for nm, c in (('train', 'C0'), ('val', 'C3')): a1.hist(pm[ps == nm], bins=30, alpha=.6, color=c, label=nm, density=True); a2.hist(pt[ps == nm], bins=30, alpha=.6, color=c, label=nm, density=True)
    a1.set_xlabel('Patch mean value'); a1.set_title('Patch brightness'); a2.set_xlabel('Patch spatial std (band-averaged)'); a2.set_title('Patch texture'); a1.legend(); f.tight_layout(); f.savefig(os.path.join(a.out, 'stat_patches.png'), dpi=300); plt.close(f)
    json.dump(out, open(os.path.join(a.out, 'stats_summary.json'), 'w'), indent=1)
    print('value range %.0f..%.0f | adjacent-band r mean %.3f | PCA: %d comps -> 90%%, %d -> 99%%' % (X.min(), X.max(), adj.mean(), n90, n99))
    print('train/val: max |mean diff| %.1f %% | max KS %.3f (band %d)' % (np.abs(rel).max(), ks.max(), int(ks.argmax())))
    print('figures ->', a.out)

if __name__ == '__main__':
    main()
