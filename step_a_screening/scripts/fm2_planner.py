#!/usr/bin/env python3
"""Planner FM2 (Fast Marching Square) và đường tham chiếu Geodesic (bản Python, chỉ lấy HÌNH HỌC).

FM2 (Garrido và cs.): tốc độ lan truyền tỷ lệ với khoảng hở, nên đường đi mượt và tránh xa vật cản
vừa phải, nằm giữa "ngắn nhất" và "xa vật cản nhất" (Voronoi).
  1. C-space: ô có khoảng hở >= bán kính nội tiếp (tâm robot đứng được).
  2. Tốc độ V = clip((edt - r) / (fm2.saturation_m - r), min_speed, 1) trong C-space.
  3. Thời gian đến T: Fast Marching (scikit-fmm) từ điểm đích với tốc độ V.
  4. Đường: đi xuống gradient của T từ điểm đi, bước fm2.step_cells ô, nội suy song tuyến.
Geodesic: như trên với V = 1, tức đường ngắn nhất liên tục trong C-space: cận dưới của L, không xét Pareto.

    python3 scripts/fm2_planner.py [--scenarios ...] [--results results] [--planners FM2Py Geodesic]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import skfmm
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import params, run_offline, scenarios  # noqa: E402


class FM2Planner:
    def __init__(self, gm, radius, saturation, min_speed, step):
        self.gm = gm
        self.ok = gm.edt >= radius
        if saturation is None:
            self.speed = np.ones_like(gm.edt)
        else:
            self.speed = np.clip((gm.edt - radius) / (saturation - radius), min_speed, 1.0)
        self.step = step

    def plan(self, sx, sy, gx, gy):
        gm = self.gm
        s = gm.world_to_cell(sx, sy)
        g = gm.world_to_cell(gx, gy)
        if not (gm.inside(*s) and gm.inside(*g) and self.ok[s] and self.ok[g]):
            return None
        phi = np.ones(self.ok.shape)
        phi[g] = -1.0
        phi = np.ma.MaskedArray(phi, mask=~self.ok)
        t = skfmm.travel_time(phi, self.speed, dx=gm.res)
        if np.ma.is_masked(t[s]):
            return None                                  # không cùng vùng liên thông
        tf = t.filled(np.inf)
        big = tf[np.isfinite(tf)].max() * 2.0
        tf[~np.isfinite(tf)] = big
        gr, gc = np.gradient(tf)
        cells = self._descend(np.array(s, float), np.array(g, float), tf, gr, gc)
        if cells is None:
            return None
        xs, ys = gm.cells_to_world(cells[:, 0], cells[:, 1])
        xs[0], ys[0], xs[-1], ys[-1] = sx, sy, gx, gy
        return np.column_stack([xs, ys])

    def _descend(self, p, goal, tf, gr, gc):
        """Đi ngược gradient của T (toạ độ ô liên tục) tới khi cách đích <= 1.5 ô.

        Nếu bước liên tục không làm T giảm (chỗ hẹp, nội suy gần biên C-space), bước sang ô láng giềng
        có T nhỏ nhất; với Fast Marching luôn có ô như vậy nên không bị kẹt.
        """
        def interp(a, q):
            return ndimage.map_coordinates(a, q[:, None], order=1)[0]

        h, w = tf.shape
        pts = [p.copy()]
        cur = interp(tf, p)
        for _ in range(int(4 * sum(tf.shape) / self.step)):
            if np.hypot(*(p - goal)) <= 1.5:
                pts.append(goal.copy())
                return np.array(pts)
            d = np.array([interp(gr, p), interp(gc, p)])
            n = np.hypot(*d)
            q = p - self.step * d / n if n > 1e-12 else p
            val = interp(tf, q)
            if not val < cur - 1e-12:
                r, c = int(round(p[0])), int(round(p[1]))
                nb = [(tf[r + dr, c + dc], r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                      if (dr or dc) and 0 <= r + dr < h and 0 <= c + dc < w]
                val, r2, c2 = min(nb)
                if not val < min(cur, tf[r, c]):
                    return None
                q = np.array([r2, c2], float)
            p, cur = q, val
            pts.append(p.copy())
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    ap.add_argument('--configs', nargs='*')
    # bản chính thức của FM2 là plugin C++ "FM2" (nav2_ws/src/hospital_planners); FM2Py giữ làm tham chiếu
    ap.add_argument('--planners', nargs='*', default=['FM2Py', 'Geodesic'])
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    r = prm['robot']['inscribed_radius_m']
    f = prm['fm2']
    sat = {'FM2Py': f['saturation_m'], 'Geodesic': None}
    for name in args.planners:
        run_offline(args.results, scen, name,
                    lambda gm, s=sat[name]: FM2Planner(gm, r, s, f['min_speed'], f['step_cells']), args.configs)


if __name__ == '__main__':
    sys.exit(main())
