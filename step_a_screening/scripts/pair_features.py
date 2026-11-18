#!/usr/bin/env python3
"""Đặc điểm của từng cặp điểm, dùng để PHÂN NHÓM khi phân tích (thay cho kịch bản dựng sẵn).

Đặc điểm được tính trên đường của planner tham chiếu (A*; nếu thiếu thì Dijkstra, rồi Voronoi),
để việc phân nhóm không phụ thuộc vào planner hay bộ chọn đang được đánh giá.
  euclid_m        khoảng cách đường chim bay
  ref_L_m         độ dài đường tham chiếu
  min_width_m     bề rộng tự do nhỏ nhất dọc đường = 2 * khoảng hở nhỏ nhất
  narrow_len_m    tổng chiều dài đoạn có bề rộng tự do < strata.narrow_width_m
  crosses_door    1 nếu đường đi qua một đa giác trong `doors` của file kịch bản
  stratum_*       nhãn nhóm: hep/thoang (narrow_len_m >= strata.narrow_len_m, mặc định trung vị),
                  dai/ngan, qua_cua/khong_qua_cua

    python3 scripts/pair_features.py [--scenarios ...] [--results results]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GridMap, params, read_pairs, rel, scenarios  # noqa: E402
from metrics import resample  # noqa: E402

REFERENCE = ['AStar', 'Dijkstra', 'Voronoi']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    res = Path(args.results)
    raw = pd.read_csv(rel(res / 'raw.csv'))
    raw = raw[(raw.found == 1) & raw.path_file.notna()]
    step = prm['metrics']['resample_step_m']
    thr = prm['strata']['narrow_width_m']
    door_polys = [d['polygon'] for d in scen.get('doors') or []]
    rows = []
    for config, cfg in scen['configs'].items():
        gm = GridMap(cfg['map'])
        door_mask = gm.polygon_mask(door_polys) if door_polys else None
        sub = raw[raw.config == config]
        for p in read_pairs(res / f'pairs_{cfg["pairs"]}.csv'):
            ref = None
            for name in REFERENCE:
                hit = sub[(sub.pair_id == p['pair_id']) & (sub.planner == name)]
                if len(hit):
                    ref = (name, hit.iloc[0].path_file)
                    break
            row = {'config': config, 'pair_id': p['pair_id'],
                   'euclid_m': round(math.hypot(p['gx'] - p['sx'], p['gy'] - p['sy']), 3)}
            if ref is None:
                rows.append(row)
                continue
            pts, length = resample(np.load(rel(ref[1])), step)
            width = 2 * gm.clearance(pts[:, 0], pts[:, 1])
            row.update({'reference': ref[0], 'ref_L_m': round(length, 3),
                        'min_width_m': round(float(width.min()), 3),
                        'narrow_len_m': round(float((width < thr).sum() * step), 3)})
            if door_mask is not None:
                cc = np.floor((pts[:, 0] - gm.ox) / gm.res).astype(int)
                rr = gm.h - 1 - np.floor((pts[:, 1] - gm.oy) / gm.res).astype(int)
                ok = (rr >= 0) & (rr < gm.h) & (cc >= 0) & (cc < gm.w)
                row['crosses_door'] = int(door_mask[rr[ok], cc[ok]].any())
            rows.append(row)
    df = pd.DataFrame(rows)
    if 'min_width_m' in df:
        narrow_thr = prm['strata']['narrow_len_m'] or df.narrow_len_m.median()
        df['stratum_width'] = np.where(df.narrow_len_m >= narrow_thr, 'hep', 'thoang')
        long_thr = prm['strata']['long_path_m'] or df.ref_L_m.median()
        df['stratum_length'] = np.where(df.ref_L_m >= long_thr, 'dai', 'ngan')
    if 'crosses_door' in df:
        df['stratum_door'] = np.where(df.crosses_door == 1, 'qua_cua', 'khong_qua_cua')
    out = rel(res / 'pair_features.csv')
    df.to_csv(out, index=False)
    print(f'{len(df)} cặp -> {out}')
    for col in [c for c in df.columns if c.startswith('stratum_')]:
        print(col, df[col].value_counts().to_dict())


if __name__ == '__main__':
    main()
