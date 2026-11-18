#!/usr/bin/env python3
"""Bước C: sinh cấu hình người đi bộ HuNavSim (hunav_loader) cho một bản đồ, tái lập được (seed cố định).

Mỗi người đi qua lại giữa hai điểm thông thoáng (khoảng hở >= 1,0 m) nhìn thấy nhau (mọi ô trên đoạn thẳng có khoảng hở
>= 0,6 m), dài 4–25 m: đi dọc hành lang / sảnh / trong phòng, như nhân viên và người nhà bệnh nhân. Phân bố theo VÙNG: các
điểm thông thoáng (lưới 1 m) được chia k-means thành n vùng, mỗi vùng một người (bắt đầu trong vùng) -> người phủ khắp
bản đồ chứ không dồn vào hành lang dài nhất. Số người theo mật độ 1 người / 100 m² sàn trống (--density). Hành vi REGULAR
của HuNavSim (mô hình lực xã hội), vận tốc mong muốn (max_vel) 0,9–1,3 m/s (đi bộ trong nhà).
    python3 step_c/scripts/make_agents.py --map step_a_screening/maps/hospital.yaml --seed 2031 \
        --out step_c/config/agents_map1.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P / 'step_a_screening' / 'scripts'))
from common import GridMap  # noqa: E402

WP_CLEAR, SEG_CLEAR, SEG_MIN, SEG_MAX, ACTOR_Z, VEL = 1.0, 0.6, 4.0, 25.0, 1.25, (0.9, 1.3)


def visible(g, a, b):
    n = int(np.hypot(*(b - a)) / (g.res / 2)) + 2
    xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    return bool(np.all(g.clearance(xs, ys) >= SEG_CLEAR))


def kmeans(x, k, rng, iters=50):
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(2), 1)
        c = np.array([x[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--n', type=int, default=None, help='số người (mặc định theo --density)')
    ap.add_argument('--density', type=float, default=0.01, help='người / m² sàn trống')
    ap.add_argument('--seed', type=int, default=2030)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    g = GridMap(P / args.map)
    rng = np.random.default_rng(args.seed)
    rr, cc = np.nonzero(g.edt >= WP_CLEAR)
    keep = (rr % 20 == 0) & (cc % 20 == 0)                   # lưới 1 m
    xs, ys = g.cells_to_world(rr[keep], cc[keep])
    cand = np.c_[xs, ys]
    n = args.n or int(round(args.density * (g.edt > 0).sum() * g.res ** 2))
    lab = kmeans(cand, n, rng)
    agents = {}
    names = []
    order = list(rng.permutation(n)) + [-1] * (3 * n)        # -1: lượt bù, vùng nào cũng được (vùng quá nhỏ)
    for region in order:
        if len(names) >= n:
            break
        members = np.nonzero(lab == region)[0] if region >= 0 else np.arange(len(cand))
        placed = False
        for ia in rng.permutation(members)[:200]:
            a = cand[ia]
            if any(np.hypot(*(a - np.array([v['init_pose']['x'], v['init_pose']['y']]))) < 2.0 for v in agents.values()):
                continue                                      # không đặt hai người chồng lên nhau lúc đầu
            dist = np.hypot(*(cand - a).T)
            goals = [j for j in rng.permutation(np.nonzero((dist >= SEG_MIN) & (dist <= SEG_MAX))[0])[:300]
                     if visible(g, a, cand[j])]
            if not goals:
                continue
            b = cand[goals[0]]
            placed = True
            break
        if not placed:
            continue
        k = len(names) + 1
        name = f'agent{k}'
        names.append(name)
        vel = round(float(rng.uniform(*VEL)), 2)
        agents[name] = {
            'id': k, 'skin': int(rng.integers(0, 8)), 'group_id': -1, 'max_vel': vel, 'radius': 0.35,
            'behavior': {'type': 1, 'configuration': 0, 'duration': 40.0, 'once': True,
                         'vel': vel, 'dist': 0.0, 'goal_force_factor': 2.0,
                         'obstacle_force_factor': 10.0, 'social_force_factor': 5.0, 'other_force_factor': 20.0},
            'init_pose': {'x': round(float(a[0]), 3), 'y': round(float(a[1]), 3), 'z': ACTOR_Z, 'h': 0.0},
            'goal_radius': 0.3, 'cyclic_goals': True, 'goals': ['g0', 'g1'],
            'g0': {'x': round(float(b[0]), 3), 'y': round(float(b[1]), 3), 'h': ACTOR_Z},
            'g1': {'x': round(float(a[0]), 3), 'y': round(float(a[1]), 3), 'h': ACTOR_Z},
        }
    params = {'map': Path(args.map).stem, 'publish_people': True, 'agents': names, **agents}
    out = P / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({'hunav_loader': {'ros__parameters': params}}, open(out, 'w'), sort_keys=False)
    print(f'{len(names)}/{n} người (vùng) -> {out}')


if __name__ == '__main__':
    main()
