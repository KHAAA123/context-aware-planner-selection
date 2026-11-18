#!/usr/bin/env python3
"""Quy tắc dự phòng: tạo bản đồ biến thể từ bản đồ gốc. KHÔNG cần chạy trong phương án đã chốt.

Chỉ chạy khi bước chạy thử cho thấy các planner gần như giống nhau trên bản đồ gốc.
  variant: clutter  -> vẽ thêm xe đẩy/giường (số lượng = obstacles.levels[tên cấu hình]),
                       các mức lồng nhau, luôn chừa lối đi >= min_passage_m.
  variant: narrow   -> (mở rộng) thanh chắn ngang hành lang tại narrow_sites, chừa khe gap_range_m.

    python3 scripts/make_map_variants.py [--scenarios config/scenarios.yaml]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EIGHT, GridMap, params, rel, save_map, scenarios  # noqa: E402


def largest_component(mask):
    labels, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return labels, 0, 0
    sizes = np.bincount(labels.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return labels, k, int(sizes[k - 1])


def anchors_connected(gm, labels, anchors):
    ids = set()
    for x, y in anchors:
        r, c = gm.world_to_cell(x, y)
        if not gm.inside(r, c) or labels[r, c] == 0:
            return False
        ids.add(int(labels[r, c]))
    return len(ids) == 1


def place_obstacles(gm, scen, prm, rng, levels):
    ob = prm['obstacles']
    n_max = max(levels.values())
    zones = scen.get('corridor_zones') or []
    zone = gm.polygon_mask([z['polygon'] for z in zones]) if zones else np.ones(gm.occ.shape, dtype=bool)
    half_pass = ob['min_passage_m'] / 2
    anchors = scen.get('anchors') or []
    occ = gm.occ.copy()
    free = gm.free.copy()
    _, _, ref_size = largest_component(gm.edt >= half_pass)
    cand_r, cand_c = np.nonzero(zone & free & (gm.edt >= 0.3))
    placed = []
    attempts = 0
    while len(placed) < n_max:
        attempts += 1
        if attempts > 5000:
            sys.exit(f'Chỉ đặt được {len(placed)}/{n_max} vật cản mà vẫn giữ lối đi. Giảm levels hoặc min_passage_m.')
        i = rng.integers(len(cand_r))
        cx, cy = gm.cells_to_world(cand_r[i], cand_c[i])
        kind = 'bed' if rng.random() < ob['bed_ratio'] else 'cart'
        wid, length = ob['bed_m'] if kind == 'bed' else ob['cart_m']
        yaw = float(rng.uniform(0, math.pi))
        rr, cc = gm.rect_cells(float(cx), float(cy), length, wid, yaw)
        if len(rr) == 0 or not free[rr, cc].all():
            continue
        free2, occ2 = free.copy(), occ.copy()
        free2[rr, cc], occ2[rr, cc] = False, True
        edt2 = ndimage.distance_transform_edt(free2) * gm.res
        if anchors:
            labels = ndimage.label(edt2 >= half_pass, structure=EIGHT)[0]
            ok = anchors_connected(gm, labels, anchors)
        else:
            _, _, size = largest_component(edt2 >= half_pass)
            ok = size >= (1 - ob['max_component_drop']) * ref_size
        if not ok:
            continue
        free, occ = free2, occ2
        placed.append({'kind': kind, 'x': round(float(cx), 3), 'y': round(float(cy), 3),
                       'yaw': round(yaw, 4), 'length': length, 'width': wid})
        snapshots = [name for name, n in levels.items() if n == len(placed)]
        for name in snapshots:
            yield name, free.copy(), occ.copy(), list(placed)


def make_narrow(gm, scen, prm, rng):
    lo, hi = prm['narrow']['gap_range_m']
    free, occ = gm.free.copy(), gm.occ.copy()
    sites = []
    for s in scen.get('narrow_sites') or []:
        cx, cy = s['center']
        yaw = math.radians(s['axis_deg'])
        gap = float(rng.uniform(lo, hi))
        # Thanh chắn: mỏng theo hướng hành lang, dài theo hướng ngang hành lang.
        br, bc = gm.rect_cells(cx, cy, s['thickness_m'], s['block_len_m'], yaw)
        keep = gm.free[br, bc]
        free[br[keep], bc[keep]] = False
        occ[br[keep], bc[keep]] = True
        gr, gc = gm.rect_cells(cx, cy, s['thickness_m'] + 2 * gm.res, gap, yaw)
        keep = gm.free[gr, gc]
        free[gr[keep], gc[keep]] = True
        occ[gr[keep], gc[keep]] = False
        sites.append({**s, 'gap_m': round(gap, 3)})
    return free, occ, sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    clutter = {n: c for n, c in scen['configs'].items() if c.get('variant') == 'clutter'}
    narrow = {n: c for n, c in scen['configs'].items() if c.get('variant') == 'narrow'}
    if not clutter and not narrow:
        print('Không có cấu hình nào khai báo variant: phương án đã chốt dùng bản đồ gốc, không cần chạy script này.')
        return
    gm = GridMap(scen['base_map'])
    if abs(gm.res - prm['map']['resolution_m']) > 1e-9:
        sys.exit(f'Độ phân giải bản đồ {gm.res} khác frozen_params ({prm["map"]["resolution_m"]}).')
    log = {'base_map': scen['base_map'], 'clutter': {}, 'narrow': []}

    if clutter:
        levels = {n: prm['obstacles']['levels'][n] for n in clutter}
        by_level = {}
        rng = np.random.default_rng(prm['obstacles']['seed'])
        for name, free, occ, placed in place_obstacles(gm, scen, prm, rng, levels):
            by_level[name] = (free, occ, placed)
        for name, cfg in clutter.items():
            free, occ, placed = by_level[name]
            out = save_map(free, occ, gm.meta, cfg['map'])
            log['clutter'][name] = placed
            print(f'{name}: thêm {len(placed)} vật cản -> {out.name}')

    if narrow:
        if not scen.get('narrow_sites'):
            sys.exit('Chưa khai báo narrow_sites.')
        free, occ, sites = make_narrow(gm, scen, prm, np.random.default_rng(prm['narrow']['seed']))
        for name, cfg in narrow.items():
            out = save_map(free, occ, gm.meta, cfg['map'])
            print(f'{name}: {len(sites)} khe hẹp, gap = {[s["gap_m"] for s in sites]} m -> {out.name}')
        log['narrow'] = sites

    out = rel(scen['base_map']).with_name(rel(scen['base_map']).stem + '_variants.json')
    out.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Nhật ký vật cản (dùng lại để spawn trong Gazebo ở Bước B):', out.name)


if __name__ == '__main__':
    main()
