#!/usr/bin/env python3
"""Hộp bao (khung mô hình) của các mô hình đồ đạc dùng cho bản đồ 3, đọc từ hình va chạm trong model.sdf.

Chỉ đọc lưới .obj, hộp, trụ (mọi mô hình Fuel dùng ở đây đều thế). Ghi `world/footprints.json`:
{tên: {"min": [x, y, z], "max": [x, y, z]}}, để build_world.py đặt đồ đạc đúng chỗ (gốc mô hình không ở tâm).

    python3 map3_hospital/scripts/model_footprints.py
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parent
LIBS = [PROJECT / 'third_party' / 'aws-robomaker-hospital-world' / 'fuel_models',
        PROJECT / 'third_party' / 'aws-robomaker-hospital-world' / 'models',
        PROJECT / 'map2_clinic' / 'world' / 'fuel_models']


def pose_mat(text):
    v = [float(t) for t in (text or '').split()] or [0.0] * 6
    x, y, z, r, p, w = (v + [0.0] * 6)[:6]
    cr, sr, cp, sp, cw, sw = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(w), np.sin(w)
    m = np.eye(4)
    m[:3, :3] = [[cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr],
                 [sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = [x, y, z]
    return m


def find_model(name):
    for lib in LIBS:
        if (lib / name / 'model.sdf').is_file():
            return lib / name
    return None


def obj_vertices(path):
    v = [line.split()[1:4] for line in open(path, encoding='utf-8', errors='ignore') if line.startswith('v ')]
    return np.array(v, float)


def geometry_points(geom, mdir):
    if geom.find('mesh') is not None:
        uri = geom.find('mesh').findtext('uri').strip()
        rel = uri.replace('model://', '')
        path = mdir.parent / rel
        if path.suffix.lower() != '.obj' or not path.is_file():
            return None
        pts = obj_vertices(path)
        sc = geom.find('mesh').findtext('scale')
        return pts * (np.array(sc.split(), float) if sc else 1.0)
    if geom.find('box') is not None:
        s = np.array(geom.find('box').findtext('size').split(), float) / 2
        return np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
    if geom.find('cylinder') is not None:
        r, h = float(geom.find('cylinder').findtext('radius')), float(geom.find('cylinder').findtext('length'))
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.c_[r * np.cos(a), r * np.sin(a)]
        return np.r_[np.c_[ring, np.full(16, -h / 2)], np.c_[ring, np.full(16, h / 2)]]
    return None


def footprint(name):
    mdir = find_model(name)
    if mdir is None:
        return None
    model = ET.parse(mdir / 'model.sdf').getroot().find('model')
    allp = []
    for link in model.findall('link'):
        lm = pose_mat(link.findtext('pose'))
        for col in link.findall('collision'):
            pts = geometry_points(col.find('geometry'), mdir)
            if pts is None or not len(pts):
                continue
            m = lm @ pose_mat(col.findtext('pose'))
            allp.append((np.c_[pts, np.ones(len(pts))] @ m.T)[:, :3])
    if not allp:
        return None
    p = np.vstack(allp)
    return {'min': p.min(0).round(3).tolist(), 'max': p.max(0).round(3).tolist(), 'dir': str(mdir.relative_to(PROJECT))}


def main():
    names = sorted({d.name for lib in LIBS if lib.is_dir() for d in lib.iterdir() if (d / 'model.sdf').is_file()})
    out = {}
    for n in names:
        fp = footprint(n)
        if fp:
            out[n] = fp
    (HERE / 'world').mkdir(exist_ok=True)
    with open(HERE / 'world' / 'footprints.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    for n, fp in out.items():
        size = np.array(fp['max']) - np.array(fp['min'])
        print(f'{n:42s} kích thước {size[0]:5.2f} x {size[1]:5.2f} x {size[2]:5.2f}  min {fp["min"]}')


if __name__ == '__main__':
    main()
