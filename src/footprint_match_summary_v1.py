import csv, sys, collections
f = sys.argv[1] if len(sys.argv) > 1 else '/workspace/data/ohs_index_v2/overlap_match.csv'
rows = [r for r in csv.DictReader(open(f)) if r['peak'] != '']
by = collections.defaultdict(list)
for r in rows: by[r['tile']].append((float(r['peak']), float(r['second']), r['scene'], r['angle'], r['row'], r['col']))
best = {t: max(v) for t, v in by.items()}
print('tiles %d | scenes %d' % (len(by), len({r['scene'] for r in rows})))
allp = sorted(p for v in by.values() for p, *_ in v)
print('peak over all tile-scene pairs: median %.2f  95%% %.2f  99%% %.2f  max %.2f' % (allp[len(allp) // 2], allp[int(.95 * len(allp))], allp[int(.99 * len(allp))], allp[-1]))
hits = sorted(((p, p - s, sc, t, a, r, c) for t, (p, s, sc, a, r, c) in best.items() if p >= 0.40 and p - s >= 0.08), reverse=True)
print('candidate overlaps (peak >= 0.40 and peak - second >= 0.08): %d of %d tiles' % (len(hits), len(by)))
for p, m, sc, t, a, r, c in hits[:25]: print('  %-14s %-44s peak %.2f margin %.2f angle %s at (%s,%s)' % (t, sc[:44], p, m, a, r, c))
cnt = collections.Counter(h[2] for h in hits)
print('scenes with candidate tiles:', dict(cnt) if cnt else 'none')
