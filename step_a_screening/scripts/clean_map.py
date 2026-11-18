#!/usr/bin/env python3
"""Làm sạch bản quét SLAM thành bản đồ dùng chung cho MỌI planner (Nav2 lẫn Voronoi) và cho các phép đo.

map_saver_cli ghi ô chưa biết bằng màu 205 nhưng đặt free_thresh 0.25, nên khi nạp lại (Nav2 lẫn
common.GridMap) màu 205 (p = 0.196) bị hiểu là TRỐNG: ngoài toà nhà, sau rèm thành chỗ đi được.
Vì vậy ở đây nhận ô chưa biết theo đúng màu điểm ảnh, và bản đồ đầu ra chỉ còn trống và vật cản:
  - đốm chưa biết nhỏ (<= map.speck_max_cells ô, liên thông 8) không chạm ô vật cản -> trống
    (nhiễu trong vùng đã quét, vd. vệt tia LiDAR thưa);
  - mọi ô chưa biết còn lại -> vật cản (vùng sau rèm, sau đồ đạc, ngoài toà nhà: bảo thủ).
Ô vật cản và ô trống của bản quét giữ nguyên.

    python3 scripts/clean_map.py [--raw maps/hospital_raw.yaml] [--out maps/hospital.yaml]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EIGHT, GridMap, params, save_map  # noqa: E402

RAW_FREE, RAW_OCC = 254, 0   # màu map_saver ghi cho ô trống / vật cản; màu khác = chưa biết


def main():
    prm = params()
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=prm['map']['raw_yaml'])
    ap.add_argument('--out', default='maps/hospital.yaml')
    args = ap.parse_args()
    max_cells = int(prm['map']['speck_max_cells'])

    g = GridMap(args.raw)
    img = np.asarray(Image.open(g.yaml_path.parent / g.meta['image']).convert('L'))
    g.free, g.occ = img == RAW_FREE, img == RAW_OCC
    unknown = ~g.free & ~g.occ
    labels, n = ndimage.label(unknown, structure=EIGHT)
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(unknown, labels, idx)
    touches_occ = ndimage.maximum(ndimage.binary_dilation(g.occ, structure=EIGHT), labels, idx).astype(bool)
    speck = np.zeros(n + 1, dtype=bool)
    speck[1:] = (sizes <= max_cells) & ~touches_occ

    free = g.free | speck[labels]
    occ = ~free
    out = save_map(free, occ, g.meta, args.out)

    a = g.res ** 2
    print(f'{args.raw} -> {out}')
    print(f'  ô chưa biết: {int(unknown.sum())} ({unknown.sum() * a:.1f} m²), {n} vùng')
    print(f'  -> trống: {int(speck[1:].sum())} đốm, {int(sizes[speck[1:]].sum())} ô')
    print(f'  -> vật cản: {int(unknown.sum() - sizes[speck[1:]].sum())} ô')
    print(f'  diện tích trống: {g.free.sum() * a:.1f} -> {free.sum() * a:.1f} m²')


if __name__ == '__main__':
    main()
