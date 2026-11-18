#!/usr/bin/env python3
"""Mô tả: tỷ lệ tới đích theo planner trên các tập của G6 (cặp mới seed 2028, chuyến dài seed 2029) -> tệp kết quả.
    python3 step_b/scripts/g6_success.py --out bao_cao_3_ban_do/G6_ty_le_toi_dich.md
"""
import argparse
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[2]
SETS = [('step_b/results_h12', 'bản đồ 1, cặp mới'), ('map2_clinic/results_h12', 'bản đồ 2, cặp mới'),
        ('map3_hospital/results_h12', 'bản đồ 3, cặp mới'), ('map3_hospital/results_long', 'bản đồ 3, chuyến dài 30–80 m')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = ['# G6: tỷ lệ tới đích theo planner (cách đích thật ≤ 0,5 m)', '',
             '| tập | lượt | A* | ThetaStar | FM2 | Voronoi | thời gian trung vị (s) |', '|---|---|---|---|---|---|---|']
    for d, name in SETS:
        o = pd.read_csv(P / d / 'outcomes.csv')
        r = [f'{o[o.planner == p].success.mean():.0%} ({int(o[o.planner == p].success.sum())}/{(o.planner == p).sum()})'
             for p in ('AStar', 'ThetaStar', 'FM2', 'Voronoi')]
        lines.append(f'| {name} | {len(o)} | ' + ' | '.join(r) + f' | {o.time_s.median():.0f} |')
    t = '\n'.join(lines)
    print(t)
    if a.out:
        (P / a.out).write_text(t, encoding='utf-8')


if __name__ == '__main__':
    main()
