#!/usr/bin/env python3
"""Chuyển file CAD Full.stl của robot thật sang mesh dùng cho URDF / Gazebo / RViz.

File gốc (xuất từ CAD, mm): trục Y hướng lên, hai bánh chủ động nằm dọc trục Z, gốc toạ độ lệch xa robot.
Đầu ra (chuẩn ROS REP 103/105, mét): x hướng trước, y sang trái, z lên; gốc = base_footprint
(mặt sàn, ngay dưới trung điểm trục hai bánh chủ động).

Hướng trước: phía LiDAR (-X của file CAD). Ở mặt phẳng quét (~355 mm) thân robot hình chữ C chỉ hở về
phía -X, nên LiDAR nhìn về -X. Nếu robot thật chạy theo +X của file, đổi --front +X.

Giảm tam giác bằng gom đỉnh theo lưới (vertex clustering) ô --cell mm, bỏ tam giác suy biến.
Chỉ để hiển thị: va chạm trong URDF dùng hình khối đơn giản.

    python3 robot_model/scripts/convert_stl.py [--src Full.stl] [--front -X] [--cell 4]
"""
import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # /home/kha/hospital_delivery_robot
STL_DT = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])


def read_stl(path):
    with open(path, 'rb') as f:
        f.read(80)
        n = struct.unpack('<I', f.read(4))[0]
        return np.fromfile(f, dtype=STL_DT, count=n)['v'].astype(np.float64)


def write_stl(path, tris):
    tris = tris.astype(np.float32)
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    out = np.zeros(len(tris), dtype=STL_DT)
    out['n'], out['v'] = nrm, tris
    with open(path, 'wb') as f:
        f.write(b'hospital_robot visual mesh (m, x forward, z up)'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        out.tofile(f)


def cluster(tris, cell):
    """Gom đỉnh vào ô lưới cạnh `cell`, thay bằng trung bình; bỏ tam giác có hai đỉnh trùng ô."""
    v = tris.reshape(-1, 3)
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    rep = np.stack([np.bincount(inv, weights=v[:, k]) / cnt for k in range(3)], axis=1)
    idx = inv.reshape(-1, 3)
    ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx = np.unique(np.sort(idx[ok], axis=1), axis=0, return_index=True)[1]
    keep = np.nonzero(ok)[0][np.sort(idx)]
    return rep[inv.reshape(-1, 3)[keep]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(ROOT / 'Full.stl'))
    ap.add_argument('--out', default=str(ROOT / 'robot_model' / 'meshes' / 'hospital_robot.stl'))
    ap.add_argument('--front', choices=['-X', '+X'], default='-X')
    ap.add_argument('--cell', type=float, default=4.0, help='ô gom đỉnh (mm)')
    args = ap.parse_args()

    t = read_stl(args.src)
    v = t.reshape(-1, 3)
    # gốc: giữa hộp bao theo X và Z (trùng trục bánh, lệch < 1 mm), đáy bánh theo Y
    org = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, v[:, 1].min(), (v[:, 2].min() + v[:, 2].max()) / 2])
    t = t - org
    s = -1.0 if args.front == '-X' else 1.0
    # x_ros = s*X, y_ros = -s*Z, z_ros = Y  (định thức +1)
    t = np.stack([s * t[..., 0], -s * t[..., 2], t[..., 1]], axis=-1)
    small = cluster(t, args.cell) / 1000.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_stl(args.out, small)
    w = small.reshape(-1, 3)
    print(f'{len(t)} -> {len(small)} tam giác, ô {args.cell} mm -> {args.out}')
    print(f'gốc CAD (mm, toạ độ file): {org.round(2).tolist()}, hướng trước: {args.front} của file')
    print(f'hộp bao (m): x {w[:, 0].min():.3f}..{w[:, 0].max():.3f}, y {w[:, 1].min():.3f}..{w[:, 1].max():.3f}, '
          f'z {w[:, 2].min():.3f}..{w[:, 2].max():.3f}')


if __name__ == '__main__':
    main()
