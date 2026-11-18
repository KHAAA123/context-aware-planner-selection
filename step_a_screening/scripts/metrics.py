#!/usr/bin/env python3
"""Việc 8: tính chỉ số nhóm A cho mọi đường trong results/raw.csv -> results/metrics.csv.

  L       độ dài (m), sau khi lấy mẫu lại đều 0.05 m
  d_min   khoảng hở nhỏ nhất (m) = min distance transform dọc đường (trên đúng bản đồ của cấu hình)
  d_mean  khoảng hở trung bình (m)
  n_turn  số lần rẽ: số chuỗi liên tiếp các đoạn 0.25 m có |Δθ| > 15°
  K       tổng độ cong (rad) = Σ|Δθ| giữa các đoạn 0.25 m
  safe    d_min >= d_safe
Đo trên đường THÔ do planner trả về, chưa qua smoother server của Nav2.

    python3 scripts/metrics.py [--scenarios ...] [--results results]
"""
import argparse
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GridMap, d_safe, params, rel, scenarios  # noqa: E402


def resample(path, step):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    path = path[keep]
    if len(path) < 2:
        return path, 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    length = float(s[-1])
    n = max(int(math.floor(length / step)), 1)
    t = np.append(np.linspace(0.0, n * step, n + 1), length) if n * step < length else np.linspace(0.0, length, n + 1)
    return np.column_stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])]), length


def turn_stats(pts, step, window, thr_deg):
    w = max(int(round(window / step)), 1)
    idx = list(range(0, len(pts), w))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    nodes = pts[idx]
    d = np.diff(nodes, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-9]
    if len(d) < 2:
        return 0, 0.0
    head = np.arctan2(d[:, 1], d[:, 0])
    dth = np.abs((np.diff(head) + math.pi) % (2 * math.pi) - math.pi)
    big = dth > math.radians(thr_deg)
    n_turn = int(np.sum(big[1:] & ~big[:-1]) + (1 if big[0] else 0))
    return n_turn, float(dth.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    mp = prm['metrics']
    ds = d_safe(prm)
    raw = pd.read_csv(rel(Path(args.results) / 'raw.csv'))
    maps = {}
    rows = []
    for r in raw.itertuples(index=False):
        out = {'config': r.config, 'pair_id': int(r.pair_id), 'planner': r.planner, 'impl': r.impl,
               'found': int(r.found), 't_server_ms': r.t_server_ms, 't_client_ms': r.t_client_ms}
        if r.found and isinstance(r.path_file, str) and r.path_file:
            if r.config not in maps:
                maps[r.config] = GridMap(scen['configs'][r.config]['map'])
            gm = maps[r.config]
            pts, length = resample(np.load(rel(r.path_file)), mp['resample_step_m'])
            clr = gm.clearance(pts[:, 0], pts[:, 1])
            n_turn, k = turn_stats(pts, mp['resample_step_m'], mp['turn_window_m'], mp['turn_threshold_deg'])
            out.update({'L': round(length, 4), 'd_min': round(float(clr.min()), 4),
                        'd_mean': round(float(clr.mean()), 4), 'n_turn': n_turn, 'K': round(k, 4),
                        'safe': int(clr.min() >= ds)})
        rows.append(out)
    df = pd.DataFrame(rows)
    out = rel(Path(args.results) / 'metrics.csv')
    df.to_csv(out, index=False)
    print(f'{len(df)} dòng -> {out}')

    # Kiểm tra: A* và Dijkstra phải cho cùng độ dài tối ưu (sai lệch <= 1 ô).
    if {'AStar', 'Dijkstra'} <= set(df['planner']):
        piv = df[df.planner.isin(['AStar', 'Dijkstra'])].pivot_table(
            index=['config', 'pair_id'], columns='planner', values='L').dropna()
        if len(piv):
            diff = (piv['AStar'] - piv['Dijkstra']).abs()
            within = float((diff <= prm['map']['resolution_m'] + 1e-6).mean())
            print(f'A* vs Dijkstra: trung vị |ΔL| = {statistics.median(diff):.3f} m, '
                  f'{within:.0%} cặp lệch <= 1 ô')


if __name__ == '__main__':
    main()
