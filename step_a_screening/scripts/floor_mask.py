#!/usr/bin/env python3
"""Ô không có sàn ở độ cao 0 -> vật cản (bổ sung cho auto_map3d.py).

AWS Hospital World: sàn (aws_robomaker_hospital_floor_01_floor) ở z = 0 nhưng mặt đất (ground_plane) ở z = -0.1 m.
Dải "hành lang" phía trên hai tháp (y 17–19 m, |x| > 6 m) KHÔNG có sàn: thấp hơn 10 cm, robot rơi bánh và kẹt (chạy
thử Bước B, cặp 13). auto_map3d.py coi mọi điểm chạm dưới 0,02 m là sàn nên đánh dấu nhầm vùng này là trống.
Ở đây đọc lưới va chạm của sàn (Collada, 10 tứ giác), áp phép biến đổi của node (rotateZ -270, rotateY 90: world x =
z gốc, y = x gốc, độ cao = y gốc), lấy các mặt có độ cao |z| < 0,02 m; tâm ô nằm ngoài các mặt đó -> vật cản.

    python3 scripts/floor_mask.py --map maps/hospital_v2.yaml --out maps/hospital.yaml

Bản đồ 2 (Open-RMF Clinic): mặt nạ sàn dựng sẵn từ lưới sàn L1 bởi map2_clinic/scripts/make_seed_map.py
(sàn trong nhà trừ giếng thang máy), cùng quy tắc: ô trống nằm ngoài mặt nạ -> vật cản.
    python3 scripts/floor_mask.py --floor-npz ../map2_clinic/maps/clinic_floor.npz \
        --map ../map2_clinic/maps/clinic_v2.yaml --out ../map2_clinic/maps/clinic.yaml
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, GridMap, save_map  # noqa: E402

DAE = (ROOT.parent / 'third_party' / 'aws-robomaker-hospital-world' / 'models' / 'aws_robomaker_hospital_floor_01_floor'
       / 'meshes' / 'aws_robomaker_hospital_floor_01_floor_collision.dae')
FLOOR_Z_TOL = 0.02
FLOOR_POSE = (-0.001425, -0.014447)      # pose của mô hình sàn trong hospital.world


def floor_polygons(dae=DAE):
    s = Path(dae).read_text()
    pos = np.array(re.search(r'<float_array id="ID5"[^>]*>([^<]+)', s).group(1).split(), float).reshape(-1, 3) * 0.01
    vcount = [int(v) for v in re.search(r'<vcount>([^<]+)', s).group(1).split()]
    stride = len(re.findall(r'<input offset="\d+"', s.split('<polylist')[1].split('</polylist>')[0]))
    p = np.array(re.search(r'<p>([^<]+)</p>', s).group(1).split(), int).reshape(-1, stride)[:, 0]
    world = np.c_[pos[:, 2] + FLOOR_POSE[0], pos[:, 0] + FLOOR_POSE[1], pos[:, 1]]   # (x, y, z) world
    polys, k = [], 0
    for n in vcount:
        polys.append(world[p[k:k + n]])
        k += n
    return polys


def floor_from_npz(path, xs, ys):
    """Tâm ô (xs, ys) có nằm trên mặt nạ sàn lưu ở .npz (hàng 0 = trên cùng, như ảnh pgm) không."""
    d = np.load(path)
    mask, res, (ox, oy) = d['floor'], float(d['resolution']), d['origin']
    c = np.floor((xs - ox) / res).astype(int)
    r = mask.shape[0] - 1 - np.floor((ys - oy) / res).astype(int)
    ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
    out = np.zeros(len(xs), bool)
    out[ok] = mask[r[ok], c[ok]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hospital_v2.yaml')
    ap.add_argument('--out', default='maps/hospital.yaml')
    ap.add_argument('--floor-npz', default=None, help='mặt nạ sàn dựng sẵn (bản đồ 2) thay cho lưới sàn AWS')
    args = ap.parse_args()
    g = GridMap(args.map)
    rr, cc = np.mgrid[0:g.h, 0:g.w]
    xs, ys = g.cells_to_world(rr.ravel(), cc.ravel())
    if args.floor_npz:
        floor = floor_from_npz(args.floor_npz, xs, ys)
        print(f'mặt nạ sàn: {args.floor_npz}')
    else:
        polys = floor_polygons()
        pts = np.c_[xs, ys]
        floor = np.zeros(len(pts), bool)
        for q in polys:
            if np.all(np.abs(q[:, 2]) < FLOOR_Z_TOL):
                floor |= Poly(q[:, :2]).contains_points(pts)
        print(f'{len(polys)} mặt sàn, {sum(np.all(np.abs(q[:, 2]) < FLOOR_Z_TOL) for q in polys)} mặt ở độ cao 0')
    floor = floor.reshape(g.h, g.w)
    lost = g.free & ~floor
    free = g.free & floor
    out = save_map(free, ~free, g.meta, args.out)
    a = g.res ** 2
    print(f'ô trống không có sàn -> vật cản: {int(lost.sum())} ô ({lost.sum() * a:.1f} m²); trống còn {free.sum() * a:.1f} m²')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
