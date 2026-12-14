#!/usr/bin/env python3
"""scene_footprints_v1.py - geographic footprint of every unlabeled OHS scene from the ENVI 'rpc info' block, and the nearest WHU-OHS cities.

The first 10 numbers of 'rpc info' are: line_off, samp_off, lat_off, lon_off, height_off, line_scale, samp_scale, lat_scale, lon_scale,
height_scale. lat_off/lon_off is the scene centre and lat_scale/lon_scale the half extent in degrees, so the box is centre +- scale.
WHU-OHS tifs carry no georeference, so the overlap check is a shortlist: the distance from each scene centre to the approximate centre of
each WHU-OHS city (coordinates typed from memory, only good to a few km, a few cities have no point and are skipped).
Usage: python3 -I scene_footprints_v1.py --data /workspace/data/ohs_unlabeled --out /workspace/data/ohs_index_v2/scene_footprints.csv
"""
import argparse, csv, glob, math, os, re

CITIES = {'Baoding': (38.87, 115.46), 'Chongqing': (29.56, 106.55), 'Fujin': (47.25, 131.98), 'Huainan': (32.63, 116.99),
          'Huhehaote': (40.84, 111.75), 'Jinzhong': (37.69, 112.75), 'Luliang': (37.52, 111.14), 'Manasi': (44.30, 86.21),
          'Nanmulin': (29.68, 89.10), 'Qingdao': (36.07, 120.38), 'Qinghuangdao': (39.94, 119.60), 'Shawan': (44.33, 85.62),
          'Shenyang': (41.80, 123.43), 'Shuozhou': (39.33, 112.43), 'Songpan': (32.65, 103.57), 'Taian': (36.20, 117.09),
          'Tongjiang': (47.64, 132.51), 'Wuzhong': (37.99, 106.20), 'Xundian': (25.56, 103.26), 'Xuzhou': (34.26, 117.18),
          'Yidu': (30.38, 111.45), 'Zhongshan': (22.52, 113.38), 'Changchun': (43.88, 125.32), 'Jilin': (43.84, 126.55),
          'Wuxi': (31.49, 120.31), 'Shanghai': (31.23, 121.47), 'Guangzhou': (23.13, 113.26), 'Xining': (36.62, 101.78),
          'Lanzhou': (36.06, 103.83), 'Hetian': (37.11, 79.92), 'Kelamayi': (45.58, 84.89), 'Anyi': (28.85, 115.37),
          'Nanchang': (28.68, 115.86), 'Changde': (29.03, 111.70), 'Changsha': (28.23, 112.94), 'Tianjin': (39.13, 117.20),
          'Tangshan': (39.63, 118.18)}

def km(a, b):
    p = math.pi / 180; dl = (b[0] - a[0]) * p; dn = (b[1] - a[1]) * p
    h = math.sin(dl / 2) ** 2 + math.cos(a[0] * p) * math.cos(b[0] * p) * math.sin(dn / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))

def rpc(path):
    t = open(path, errors='ignore').read(); m = re.search(r'rpc info\s*=\s*\{([^}]*)\}', t, re.I | re.S)
    if not m: return None
    v = [float(x) for x in m.group(1).replace('\n', ' ').split(',') if x.strip()]
    return v if len(v) >= 10 else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--near-km', type=float, default=120.0); a = ap.parse_args(); rows = []
    for h in sorted(glob.glob(os.path.join(a.data, '*.hdr'))):
        v = rpc(h); s = os.path.basename(h)[:-4]
        if v is None: print('%s: no rpc info' % s); continue
        lat, lon, dlat, dlon = v[2], v[3], v[7], v[8]
        near = sorted((km((lat, lon), c), n) for n, c in CITIES.items())[:3]
        flag = 'CHECK' if near[0][0] < a.near_km else ''
        rows.append([s, round(lat, 4), round(lon, 4), round(lat - dlat, 4), round(lat + dlat, 4), round(lon - dlon, 4), round(lon + dlon, 4),
                     ' | '.join('%s %.0f km' % (n, d) for d, n in near), flag])
        print('%-50s centre %.3f N %.3f E | nearest: %s %s' % (s, lat, lon, rows[-1][-2], flag))
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['scene', 'lat_c', 'lon_c', 'lat_min', 'lat_max', 'lon_min', 'lon_max', 'nearest_whu_cities', 'flag'])
        w.writerows(rows)
    print('\nscenes: %d | flagged (nearest WHU city < %.0f km): %d -> %s' % (len(rows), a.near_km, sum(1 for r in rows if r[-1]), a.out))

if __name__ == '__main__':
    main()
