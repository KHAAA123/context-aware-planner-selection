#!/usr/bin/env python3
"""Việc 6: planner Voronoi (bản Python) cho Bước A. Chỉ dùng phần HÌNH HỌC của đường đi;
thời gian tính của bản Python không được so với các planner C++ của Nav2.

Thuật toán:
  1. Vùng tâm robot đứng được: edt >= bán kính nội tiếp.
  2. Làm mảnh vùng đó thành "xương" (skeletonize) ~ sơ đồ Voronoi tổng quát (GVD).
  3. Đồ thị 8 láng giềng trên các điểm ảnh của xương.
  4. Nối điểm đi/đến vào xương bằng BFS trong vùng đứng được; A* trên đồ thị xương.

    python3 scripts/voronoi_planner.py [--scenarios ...] [--results results]
"""
import argparse
import math
import sys
from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import params, run_offline, scenarios  # noqa: E402

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class VoronoiPlanner:
    def __init__(self, gm, radius):
        self.gm = gm
        self.ok = gm.edt >= radius
        self.skel = skeletonize(self.ok)
        rr, cc = np.nonzero(self.skel)
        self.graph = nx.Graph()
        sk = self.skel
        for r, c in zip(rr, cc):
            for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
                r2, c2 = r + dr, c + dc
                if 0 <= r2 < gm.h and 0 <= c2 < gm.w and sk[r2, c2]:
                    self.graph.add_edge((r, c), (r2, c2), weight=math.hypot(dr, dc))

    def _to_skeleton(self, start):
        """BFS 8 láng giềng trong vùng đứng được từ start tới ô xương gần nhất."""
        h, w = self.ok.shape
        if not self.ok[start]:
            return None
        if self.skel[start] and start in self.graph:
            return [start]
        parent = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            for dr, dc in NB:
                nxt = (cur[0] + dr, cur[1] + dc)
                if not (0 <= nxt[0] < h and 0 <= nxt[1] < w) or nxt in parent or not self.ok[nxt]:
                    continue
                parent[nxt] = cur
                if self.skel[nxt] and nxt in self.graph:
                    chain = [nxt]
                    while parent[chain[-1]] is not None:
                        chain.append(parent[chain[-1]])
                    return chain[::-1]
                q.append(nxt)
        return None

    def plan(self, sx, sy, gx, gy):
        s = self.gm.world_to_cell(sx, sy)
        g = self.gm.world_to_cell(gx, gy)
        if not (self.gm.inside(*s) and self.gm.inside(*g)):
            return None
        head = self._to_skeleton(s)
        tail = self._to_skeleton(g)
        if head is None or tail is None:
            return None

        def h(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        try:
            mid = nx.astar_path(self.graph, head[-1], tail[-1], heuristic=h, weight='weight')
        except nx.NetworkXNoPath:
            return None
        cells = head + mid[1:] + tail[::-1][1:]
        rr = np.array([c[0] for c in cells])
        cc = np.array([c[1] for c in cells])
        xs, ys = self.gm.cells_to_world(rr, cc)
        xs[0], ys[0], xs[-1], ys[-1] = sx, sy, gx, gy
        return np.column_stack([xs, ys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    ap.add_argument('--configs', nargs='*')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    radius = prm['robot']['inscribed_radius_m']
    # bản chính thức là plugin C++ "Voronoi" (nav2_ws/src/hospital_planners); bản Python giữ làm tham chiếu
    run_offline(args.results, scen, 'VoronoiPy', lambda gm: VoronoiPlanner(gm, radius), args.configs)


if __name__ == '__main__':
    sys.exit(main())
