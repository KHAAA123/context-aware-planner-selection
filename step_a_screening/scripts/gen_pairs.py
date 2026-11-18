#!/usr/bin/env python3
"""Việc 4: sinh cặp điểm đi - đến MỘT LẦN, dùng chung cho mọi planner (thiết kế ghép cặp).

Mỗi nhóm trong `pair_groups` của file kịch bản tạo ra results/pairs_<nhóm>.csv với seed cố định;
mọi planner (Nav2 và Voronoi) đều đọc đúng file này, nên chạy trên cùng các cặp và cùng hướng ban đầu.
  kind: free    -> điểm ở bất kỳ ô trống nào cách vật cản >= d_safe, trong vùng liên thông LỚN NHẤT
                   (bỏ các túi nhỏ bị tách rời như khoang có rèm), khoảng cách đi–đến trong
                   [min_dist_m, max_dist_m].
  kind: narrow  -> (mở rộng) điểm ở hai phía một khe hẹp trong narrow_sites.

    python3 scripts/gen_pairs.py [--scenarios ...] [--n 200] [--results results]
    python3 scripts/gen_pairs.py --pilot      # 50 cặp chạy thử, seed riêng -> results_pilot/
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PAIR_FIELDS, GridMap, d_safe, params, passable_labels, scenarios, write_csv  # noqa: E402


def pairs_free(gm, prm, n, rng, zones=None, dist=None):
    ds = d_safe(prm)
    labels = passable_labels(gm.edt, prm['robot']['inscribed_radius_m'])
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = (gm.edt >= ds) & (labels == int(np.argmax(sizes)))
    if zones:
        mask &= gm.polygon_mask(zones)
    rr, cc = np.nonzero(mask)
    if len(rr) < 2:
        sys.exit('Không có ô hợp lệ để đặt điểm đi/đến.')
    xs, ys = gm.cells_to_world(rr, cc)
    lo, hi = dist or (prm['pairs']['min_dist_m'], prm['pairs']['max_dist_m'])
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            sys.exit(f'Chỉ sinh được {len(out)}/{n} cặp. Kiểm tra min/max_dist_m so với kích thước bản đồ.')
        i, j = rng.integers(len(rr), size=2)
        if labels[rr[i], cc[i]] != labels[rr[j], cc[j]]:
            continue
        if not lo <= math.hypot(xs[i] - xs[j], ys[i] - ys[j]) <= hi:
            continue
        out.append((xs[i], ys[i], xs[j], ys[j]))
    return out


def pairs_narrow(gm, scen, prm, n, rng):
    ds = d_safe(prm)
    labels = passable_labels(gm.edt, prm['robot']['inscribed_radius_m'])
    sites = scen.get('narrow_sites') or []
    if not sites:
        sys.exit('Chưa khai báo narrow_sites.')
    lo, hi = prm['pairs']['narrow_offset_m']
    lat = prm['pairs']['narrow_lateral_m']

    def ok(x, y):
        r, c = gm.world_to_cell(x, y)
        return gm.inside(r, c) and gm.edt[r, c] >= ds and labels[r, c] > 0, (r, c)

    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries > 500 * n:
            sys.exit(f'Chỉ sinh được {len(out)}/{n} cặp qua khe hẹp. Kiểm tra narrow_sites.')
        s = sites[rng.integers(len(sites))]
        cx, cy = s['center']
        a = math.radians(s['axis_deg'])
        ax, ay, nx, ny = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
        d1, d2 = rng.uniform(lo, hi, size=2)
        l1, l2 = rng.uniform(-lat, lat, size=2)
        p = (cx - ax * d1 + nx * l1, cy - ay * d1 + ny * l1)
        q = (cx + ax * d2 + nx * l2, cy + ay * d2 + ny * l2)
        if rng.random() < 0.5:
            p, q = q, p
        okp, cp = ok(*p)
        okq, cq = ok(*q)
        if okp and okq and labels[cp] == labels[cq]:
            out.append((p[0], p[1], q[0], q[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--results', default=None)
    ap.add_argument('--pilot', action='store_true', help='cặp chạy thử: pilot.n_pairs, pilot.seed, pilot.results_dir')
    ap.add_argument('--seed', type=int, default=None, help='thay seed đóng băng (tập cặp độc lập, PREREG_H1_1)')
    ap.add_argument('--dist', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'),
                    help='thay khoảng cách đường chim bay đi–đến (m), vd. chuyến dài 30 80 (PREREG_H1_2)')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    src = prm['pilot'] if args.pilot else prm['pairs']
    n = args.n or (src['n_pairs'] if args.pilot else src['n_per_config'])
    results = args.results or (src['results_dir'] if args.pilot else 'results')
    rng = np.random.default_rng(src['seed'] if args.seed is None else args.seed)
    for g, spec in scen['pair_groups'].items():
        gm = GridMap(spec['sample_map'])
        if spec.get('kind', 'free') == 'narrow':
            pts = pairs_narrow(gm, scen, prm, n, rng)
        else:
            zones = [z['polygon'] for z in scen.get('corridor_zones') or []] if spec.get('restrict_to_zones') else None
            pts = pairs_free(gm, prm, n, rng, zones, args.dist)
        rows = [{'group': g, 'pair_id': k, 'sx': round(sx, 3), 'sy': round(sy, 3),
                 'syaw': round(float(rng.uniform(-math.pi, math.pi)), 4),
                 'gx': round(gx, 3), 'gy': round(gy, 3),
                 'gyaw': round(float(rng.uniform(-math.pi, math.pi)), 4)}
                for k, (sx, sy, gx, gy) in enumerate(pts)]
        out = Path(results) / f'pairs_{g}.csv'
        write_csv(out, PAIR_FIELDS, rows)
        print(f'Nhóm {g}: {len(rows)} cặp (rút trên {spec["sample_map"]}) -> {out}')


if __name__ == '__main__':
    main()
