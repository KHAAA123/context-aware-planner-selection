#!/usr/bin/env python3
"""Tạo world Gazebo Classic chỉ gồm tầng L1 của Open-RMF Clinic cho thí nghiệm (bản đồ 2).

Đầu vào: world/clinic.world do `building_map_generator gazebo` sinh từ clinic.building.yaml (rmf_demos humble d79ac6f).
Bỏ đi (ghi vào bài báo):
  - tầng L2 (mô hình clinic_L2 và mọi đồ đạc có cao độ >= 5 m; L2 ở cao độ 10 m);
  - mọi cánh cửa (mô hình có khớp trượt/xoay hoặc plugin cửa của RMF): cửa coi như MỞ, Bước A/B không mô phỏng
    điều khiển cửa;
  - thang máy (cabin, cửa giếng): ô giếng thang được đánh dấu vật cản ở bước mặt nạ sàn;
  - robot của Open-RMF (DeliveryRobot, TinyRobot) và cây trang trí ngoài trời (Oak, Pine).
Giữ nguyên: tường, sàn L1, mọi đồ đạc và mô hình người tĩnh ở L1.

    python3 map2_clinic/scripts/make_l1_world.py
"""
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / 'world' / 'clinic.world'
OUT = HERE / 'world' / 'clinic_L1.world'
DROP_URI = ('DeliveryRobot', 'TinyRobot', 'Oak', 'Pine', 'clinic_L2')
L2_MIN_Z = 5.0


def z_of(elem):
    p = elem.find('pose')
    if p is None or not (p.text or '').split():
        return 0.0
    return float(p.text.split()[2])


def main():
    tree = ET.parse(SRC)
    world = tree.getroot().find('world')
    removed = {'tầng L2': 0, 'cửa': 0, 'thang máy': 0, 'robot/cây': 0}
    for child in list(world):
        if child.tag == 'include':
            uri = (child.findtext('uri') or '').replace('model://', '')
            name = child.findtext('name') or ''
            if uri in DROP_URI:
                removed['tầng L2' if uri == 'clinic_L2' else 'robot/cây'] += 1
                world.remove(child)
            elif z_of(child) >= L2_MIN_Z:
                removed['tầng L2'] += 1
                world.remove(child)
            elif 'lift' in name.lower():
                removed['thang máy'] += 1
                world.remove(child)
        elif child.tag == 'model':
            name = child.get('name', '')
            plugins = ' '.join(p.get('filename', '') for p in child.iter('plugin'))
            if 'lift' in name.lower() or 'lift' in plugins.lower():
                removed['thang máy'] += 1
                world.remove(child)
            elif ('door' in plugins.lower() or 'door' in name.lower()
                  or any(j.get('type') in ('prismatic', 'revolute') for j in child.iter('joint'))):
                # cánh cửa: bản Gazebo Classic không có plugin, nhận ra bằng khớp trượt/xoay nối với world
                removed['cửa'] += 1
                world.remove(child)
            elif z_of(child) >= L2_MIN_Z:
                removed['tầng L2'] += 1
                world.remove(child)
    tree.write(OUT, encoding='utf-8', xml_declaration=True)
    left = [c for c in world if c.tag in ('include', 'model')]
    print(f'Đã bỏ: {removed}; còn {len(left)} mô hình -> {OUT}')


if __name__ == '__main__':
    main()
