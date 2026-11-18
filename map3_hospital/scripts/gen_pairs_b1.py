#!/usr/bin/env python3
"""B1 (step_b/PREREG_B1.md): 100 cặp đi–đến MỚI (seed 2031) dùng chung cho cả bốn mức bố cục.

Luật như mọi tập cặp của bài (`step_a_screening/scripts/gen_pairs.py`, pairs_free: điểm cách vật cản >= d_safe trong vùng
liên thông lớn nhất, đường chim bay trong [min_dist_m, max_dist_m] của tham số đóng băng, hướng ngẫu nhiên), nhưng rút trên
bản đồ L3 (chật nhất). Các mức lồng nhau (L3 ⊇ L2 ⊇ L1 ⊇ L0 về vật cản) nên cặp hợp lệ ở L3 hợp lệ và liên thông ở mọi
mức; script kiểm lại điều đó trên từng mức.
    python3 map3_hospital/scripts/gen_pairs_b1.py      # -> map3_hospital/results_b1/pairs_H_khoa.csv
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'step_a_screening' / 'scripts'))
from common import PAIR_FIELDS, GridMap, d_safe, params, passable_labels, write_csv  # noqa: E402
from gen_pairs import pairs_free  # noqa: E402

SEED, N = 2031, 100


def main():
    prm = params()
    rng = np.random.default_rng(SEED)
    gm = GridMap(HERE / 'b1' / 'L3.yaml')
    pts = pairs_free(gm, prm, N, rng)
    rows = [{'group': 'H', 'pair_id': k, 'sx': round(sx, 3), 'sy': round(sy, 3),
             'syaw': round(float(rng.uniform(-math.pi, math.pi)), 4), 'gx': round(gx, 3), 'gy': round(gy, 3),
             'gyaw': round(float(rng.uniform(-math.pi, math.pi)), 4)} for k, (sx, sy, gx, gy) in enumerate(pts)]
    ds = d_safe(prm)
    for lv in range(4):
        g = GridMap(HERE / 'b1' / f'L{lv}.yaml')
        lab = passable_labels(g.edt, prm['robot']['inscribed_radius_m'])
        for r in rows:
            cs, cg = g.world_to_cell(r['sx'], r['sy']), g.world_to_cell(r['gx'], r['gy'])
            assert g.edt[cs] >= ds and g.edt[cg] >= ds and lab[cs] == lab[cg] > 0, (lv, r)
    out = HERE / 'results_b1' / 'pairs_H_khoa.csv'
    out.parent.mkdir(exist_ok=True)
    write_csv(out, PAIR_FIELDS, rows)
    d = [math.hypot(r['sx'] - r['gx'], r['sy'] - r['gy']) for r in rows]
    print(f'{len(rows)} cặp -> {out}; đường chim bay {min(d):.1f}–{max(d):.1f} m, TB {np.mean(d):.1f} m; hợp lệ ở L0–L3')


if __name__ == '__main__':
    main()
