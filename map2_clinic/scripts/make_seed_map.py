#!/usr/bin/env python3
"""Bản đồ gợi ý và mặt nạ sàn cho Open-RMF Clinic L1, dựng thẳng từ hình học của world (không quét SLAM).

  - Sàn: chỉ `floor_1` (bên trong toà nhà, mặt trên ở z = 0). `floor_2` là sân ngoài trời phía nam (xe cứu thương,
    ô tô, sân chơi) -> không thuộc vùng thí nghiệm, như cách làm với AWS (robot giao thuốc chỉ chạy trong nhà).
  - Tường: mặt trên (z = 2,5 m) của lưới tường `wall_1`, dịch theo pose của link tường.
  - Giếng thang máy (đã bỏ cabin ở make_l1_world.py): bệ 2,5 x 3,0 m tại pose cabin trong clinic.world -> vật cản.
Đầu ra (cùng lưới 0,05 m, khung world):
  maps/clinic_seed.yaml/.pgm   trống = sàn trong nhà - tường (nới 1 ô) - thang máy: chỉ để đặt lưới điểm cho auto_map3d
  maps/clinic_floor.npz        mặt nạ "có sàn đi được" (sàn trong nhà - thang máy) cho bước mặt nạ sàn

    python3 map2_clinic/scripts/make_seed_map.py
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'step_a_screening' / 'scripts'))
from common import save_map  # noqa: E402

WORLD_FULL = HERE / 'world' / 'clinic.world'
LEVEL = HERE / 'world' / 'models' / 'clinic_L1'
RES, OX, OY, W, H = 0.05, 2.0, -47.0, 1090, 850          # x 2,0..56,5 m; y -47,0..-4,5 m
LIFT_SIZE = (2.5, 3.0)


def link_poses():
    sdf = ET.parse(LEVEL / 'model.sdf').getroot()
    out = {}
    for link in sdf.iter('link'):
        p = link.findtext('pose')
        out[link.get('name')] = [float(v) for v in p.split()] if p else [0.0] * 6
    return out


def obj_triangles(path, offset):
    verts, tris = [], []
    for line in open(path, encoding='utf-8'):
        if line.startswith('v '):
            verts.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(t.split('/')[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):                       # tam giác hoá đa giác
                tris.append((idx[0], idx[k], idx[k + 1]))
    v = np.array(verts) + np.array(offset[:3])
    return v[np.array(tris)]


def rasterize(tris2d):
    """Ô có tâm nằm trong ít nhất một tam giác (2D)."""
    mask = np.zeros((H, W), bool)
    for t in tris2d:
        x0, y0 = t.min(0)
        x1, y1 = t.max(0)
        c0, c1 = max(int((x0 - OX) / RES) - 1, 0), min(int((x1 - OX) / RES) + 1, W - 1)
        r0, r1 = max(int((y0 - OY) / RES) - 1, 0), min(int((y1 - OY) / RES) + 1, H - 1)
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        px, py = OX + (cc + 0.5) * RES, OY + (rr + 0.5) * RES
        (ax, ay), (bx, by), (qx, qy) = t
        den = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
        if abs(den) < 1e-12:
            continue
        l1 = ((by - qy) * (px - qx) + (qx - bx) * (py - qy)) / den
        l2 = ((qy - ay) * (px - qx) + (ax - qx) * (py - qy)) / den
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
        mask[rr[inside], cc[inside]] = True
    return np.flipud(mask)                                          # hàng 0 = trên cùng (như ảnh pgm)


def lift_mask():
    mask = np.zeros((H, W), bool)
    w = ET.parse(WORLD_FULL).getroot().find('world')
    cc, rr = np.meshgrid(np.arange(W), np.arange(H))
    px, py = OX + (cc + 0.5) * RES, OY + (H - 1 - rr + 0.5) * RES
    for m in w.findall('model'):
        name = m.get('name', '')
        if not name.startswith('lift_'):
            continue
        x, y, z, _, _, yaw = [float(v) for v in m.findtext('pose').split()]
        if z >= 5.0:
            continue
        dx, dy = px - x, py - y
        u = dx * np.cos(yaw) + dy * np.sin(yaw)
        v = -dx * np.sin(yaw) + dy * np.cos(yaw)
        mask |= (np.abs(u) <= LIFT_SIZE[0] / 2 + 0.05) & (np.abs(v) <= LIFT_SIZE[1] / 2 + 0.05)
    return mask


def main():
    poses = link_poses()
    floor_t = obj_triangles(LEVEL / 'meshes' / 'floor_1.obj', poses.get('floor_1', [0] * 6))
    floor = rasterize(floor_t[:, :, :2])
    wall_t = obj_triangles(LEVEL / 'meshes' / 'wall_1.obj', poses.get('wall_1', [0] * 6))
    top = wall_t[np.all(wall_t[:, :, 2] >= wall_t[:, :, 2].max() - 1e-6, axis=1)]
    walls = rasterize(top[:, :, :2])
    lifts = lift_mask()
    walk_floor = floor & ~lifts
    free = walk_floor & ~ndimage.binary_dilation(walls, iterations=1)
    meta = {'resolution': RES, 'origin': [OX, OY, 0.0]}
    (HERE / 'maps').mkdir(exist_ok=True)
    save_map(free, ~free, meta, HERE / 'maps' / 'clinic_seed.yaml')
    np.savez_compressed(HERE / 'maps' / 'clinic_floor.npz', floor=walk_floor, resolution=RES, origin=[OX, OY], shape=[H, W])
    a = RES ** 2
    print(f'sàn trong nhà {floor.sum() * a:.0f} m², tường {walls.sum() * a:.0f} m², thang máy {lifts.sum() * a:.1f} m², '
          f'trống gợi ý {free.sum() * a:.0f} m²')


if __name__ == '__main__':
    main()
