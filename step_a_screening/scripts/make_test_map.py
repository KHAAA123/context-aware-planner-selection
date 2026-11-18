#!/usr/bin/env python3
"""Tạo một bản đồ bệnh viện giả lập (60 x 30 m) để chạy thử toàn bộ quy trình khi chưa có AWS Hospital World.

    python3 scripts/make_test_map.py      # -> maps/test_hospital.yaml + config/scenarios_test.yaml
Bản đồ này chỉ để kiểm tra script, KHÔNG dùng cho kết quả của bài báo.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, save_map  # noqa: E402

RES, W_M, H_M = 0.05, 60.0, 30.0


def main():
    h, w = int(H_M / RES), int(W_M / RES)
    free = np.zeros((h, w), dtype=bool)

    def carve(x0, y0, x1, y1):  # toạ độ mét, gốc ở góc dưới trái
        r0, r1 = h - int(y1 / RES), h - int(y0 / RES)
        free[max(r0, 0):r1, int(x0 / RES):int(x1 / RES)] = True

    carve(2, 13.5, 58, 16.5)          # hành lang chính, rộng 3 m
    carve(10, 2, 12.4, 28)            # hành lang dọc trái, rộng 2.4 m
    carve(44, 2, 46.4, 28)            # hành lang dọc phải
    for x in (14, 22, 30, 36):        # phòng bệnh hai bên hành lang chính
        carve(x, 17, x + 5.5, 25)     # phòng phía trên
        carve(x + 2, 16.4, x + 3, 17.1)   # cửa 1.0 m
        carve(x, 5, x + 5.5, 13)      # phòng phía dưới
        carve(x + 2, 12.9, x + 3, 13.6)
    occ = ~free
    meta = {'resolution': RES, 'origin': [0.0, 0.0, 0.0]}
    out = save_map(free, occ, meta, 'maps/test_hospital.yaml')

    doors = []
    for x in (14, 22, 30, 36):
        doors.append({'name': f'cua_tren_{x}', 'polygon': [[x + 2, 16.3], [x + 3, 16.3], [x + 3, 17.2], [x + 2, 17.2]]})
        doors.append({'name': f'cua_duoi_{x}', 'polygon': [[x + 2, 12.8], [x + 3, 12.8], [x + 3, 13.7], [x + 2, 13.7]]})
    scen = {
        'base_map': 'maps/test_hospital.yaml',
        'configs': {
            'H': {'map': 'maps/test_hospital.yaml', 'pairs': 'H'},
            # Bật để thử quy tắc dự phòng; cặp điểm khi đó được rút trên bản đồ nhiều vật cản hơn.
            'H_clutter': {'map': 'maps/test_hospital_clutter.yaml', 'pairs': 'H', 'variant': 'clutter'},
        },
        'pair_groups': {'H': {'kind': 'free', 'sample_map': 'maps/test_hospital_clutter.yaml'}},
        'doors': doors,
        'corridor_zones': [
            {'name': 'chinh', 'polygon': [[2, 13.5], [58, 13.5], [58, 16.5], [2, 16.5]]},
            {'name': 'doc_trai', 'polygon': [[10, 2], [12.4, 2], [12.4, 28], [10, 28]]},
            {'name': 'doc_phai', 'polygon': [[44, 2], [46.4, 2], [46.4, 28], [44, 28]]},
        ],
        'anchors': [[3, 15], [57, 15], [11.2, 3], [11.2, 27], [45.2, 3], [45.2, 27]],
        'narrow_sites': [],
    }
    with open(ROOT / 'config' / 'scenarios_test.yaml', 'w', encoding='utf-8') as f:
        f.write('# Sinh tự động bởi scripts/make_test_map.py - chỉ dùng để chạy thử.\n')
        yaml.safe_dump(scen, f, sort_keys=False, allow_unicode=True)
    print('Đã tạo', out, 'và config/scenarios_test.yaml')


if __name__ == '__main__':
    main()
