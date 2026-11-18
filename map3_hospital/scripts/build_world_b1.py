#!/usr/bin/env python3
"""B1 (step_b/PREREG_B1.md): bốn mức bố cục của bản đồ 3 — cùng vỏ, cùng phòng, cùng toạ độ, chỉ hẹp dần hành lang và cửa.
Bọc `build_world.py` (không sửa bản gốc): dựng đúng thế giới L0 (seed 2026), rồi THÊM vật cản tĩnh hình hộp.

  L0  như bản đồ 3 (hành lang khoa 2,4 m, hành lang chính 3,0 m, hành lang ngang 2,4 m, lối tắt 1,8 m; cửa buồng 1,2 m).
  L1  mức tối thiểu chung của TCVN 4470:2012 mục 6.1 (hành lang bên 1,8 m, hành lang giữa 2,4 m) và cửa một cánh 0,9 m
      (TCVN 9214:2012 mục 6.2.3), tính theo bề rộng THÔNG THUỶ (L0: hành lang khoa 2,25 m, chính 2,85 m, ngang 2,2 m giữa
      hai mặt tường): dải tủ cao 1,2 m, sâu 0,45 / 0,45 / 0,40 m dọc tường CÓ đồ đạc hành lang sẵn (tường buồng bệnh, tường
      bắc hành lang chính, tường ngoài), ngắt ở đồ đạc và lỗ cửa (chừa 0,1 m); cửa 1,2 -> 0,9 m, cửa hai cánh 1,4 -> 1,2 m
      bằng đoạn tường nối dài. Lối tắt giữ nguyên. Không có tường dưới chuẩn.
  L2  L1 + xe đỗ (hộp 0,7 x 0,55 m, cao 1,0 m) ở phía ĐỐI DIỆN: giữa mỗi đoạn tường đặc phía khối phụ trợ của hành lang khoa
      và mỗi 4 m dọc tường nam hành lang chính, chỉ ở chỗ lối trống tại chỗ còn >= 1,2 m.
  L3  L2 + hàng xe dày (mỗi 1,5 m dọc các đoạn tường đặc phía khối phụ trợ của hành lang khoa) và giường đẩy đỗ
      (2,0 x 0,9 m) dọc tường nam hành lang chính xen giữa các xe, chỉ ở chỗ lối trống tại chỗ >= 0,9 m (= một cửa).
      Các mức lồng nhau: L3 ⊇ L2 ⊇ L1.
Mọi vị trí tính theo luật cố định (không ngẫu nhiên). Một vật bị bỏ nếu làm lối trống tại chỗ nhỏ hơn mức tối thiểu của
mức đó, chắn lỗ cửa (nới 0,4 m) hoặc đè lên vật có sẵn.

Bản đồ: bản đồ thí nghiệm / định vị của mức Lk = bản đồ L0 ĐÃ QUÉT (`maps/hospital3.yaml`, `hospital3_loc.yaml`) cộng ô
có tâm nằm trong các hộp thêm (hộp đặc, cao 1,0–1,2 m: cắt cả dải cao robot 0,03–1,17 m lẫn lát định vị 0,355 m).
Đầu ra (map3_hospital/b1/): L{k}.world, L{k}.yaml/.pgm, L{k}_loc.yaml/.pgm, L{k}_them.json (danh sách hộp thêm),
b1_kiem_tra.md (bề rộng, liên thông vùng d_safe), b1_L{k}.png.
    python3 map3_hospital/scripts/build_world_b1.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(HERE.parent / 'step_a_screening' / 'scripts'))
import build_world as bw  # noqa: E402
from common import GridMap, d_safe, params  # noqa: E402

OUT = HERE / 'b1'
STRIP_H = 1.2
CLEAR_L1 = {'ward': 1.8, 'main': 2.4, 'cross': 1.8}   # bề rộng THÔNG THUỶ mục tiêu của L1 (TCVN 4470 mục 6.1)
STRIP_D = 0.45                     # sâu dải tủ hành lang khoa (2,25 -> 1,8 m thông thuỷ)
CART = (0.7, 0.55, 1.0)            # dài dọc tường, sâu, cao
BED = (2.0, 0.9, 1.0)
CLEAR_MIN = {2: 1.2, 3: 0.9}
DOOR_ONE, DOOR_TWO = 0.9, 1.2
GAP = 0.1                          # khe giữa dải tủ và lỗ cửa / đồ đạc có sẵn
T = bw.T_INT


def build_l0():
    fp = json.load(open(HERE / 'world' / 'footprints.json', encoding='utf-8'))
    doors = []                     # (y tường, a, b, loại) chỉ các CỬA (không phải lỗ mở hành lang)
    orig = bw.support_room

    def rec(b, band, f, x0, x1, ya, yb, y_ward, y_main):
        gw, gm = orig(b, band, f, x0, x1, ya, yb, y_ward, y_main)
        for y, gaps in ((y_ward, gw), (y_main, gm)):
            for a, c in gaps:
                if not (f == 'nurse' and y == y_ward):          # mặt trước trạm điều dưỡng là quầy mở, không phải cửa
                    doors.append((y, a, c, 'support'))
        return gw, gm
    bw.support_room = rec
    b = bw.Builder(fp)
    bw.build(b)
    bw.support_room = orig
    for y in (bw.ROOM_S[1], bw.ROOM_N[0]):                      # cửa buồng bệnh + khoa dược / phòng họp
        for wx0, wx1 in ((0.0, bw.CORE[0]), (bw.CORE[1], bw.BX)):
            for i in range(int(round((wx1 - wx0) / bw.ROOM_W))):
                x0 = wx0 + i * bw.ROOM_W
                doors.append((y, x0 + 0.35, x0 + 0.35 + bw.DOOR_ROOM, 'room'))
        mid = (bw.CORE[0] + bw.CORE[1]) / 2
        doors.append((y, mid - 0.7, mid + 0.7, 'double'))
    return b, doors


def item_boxes(b):
    return [tuple(r) for r in bw.item_rects(b)]


def overlap(r, boxes, m=0.0):
    x0, y0, x1, y1 = r
    return any(x0 - m < c1 and c0 < x1 + m and y0 - m < d1 and d0 < y1 + m for c0, d0, c1, d1 in boxes)


def wall_segments(b, y):
    """Đoạn tường ngang tại y (đặc), theo x."""
    return sorted((w[0], w[2]) for w in b.walls if abs((w[1] + w[3]) / 2 - y) < 1e-6 and w[2] - w[0] > w[3] - w[1])


def vwall_segments(b, x):
    return sorted((w[1], w[3]) for w in b.walls if abs((w[0] + w[2]) / 2 - x) < 1e-6 and w[3] - w[1] > w[2] - w[0])


def strips(b, existing):
    """Dải tủ L1: (hộp, chiều cao). Sâu = thông thuỷ L0 − thông thuỷ mục tiêu. Đặt CÙNG phía với đồ đạc hành lang có sẵn
    (ngắt ở đồ đạc và lỗ cửa), để L1 chỉ hẹp tới đúng mức tiêu chuẩn: hành lang khoa dọc tường buồng bệnh, hành lang chính
    dọc tường bắc, hành lang ngang dọc tường ngoài."""
    out = []
    depth = {'ward': (bw.COR_S[1] - bw.COR_S[0] - T) - CLEAR_L1['ward'],
             'main': (bw.MAIN[1] - bw.MAIN[0] - T) - CLEAR_L1['main'],
             'cross': (bw.CROSS_W[1] - bw.CROSS_W[0] - T / 2 - bw.T_EXT / 2) - CLEAR_L1['cross']}

    def pieces(a, c, cuts):
        xs = [a]
        for u, v in sorted(cuts):
            xs += [u, v]
        xs.append(c)
        return [(u, v) for u, v in zip(xs[::2], xs[1::2]) if v - u > 0.3]

    def along_h(y_wall, side, d):
        y_in = y_wall + side * T / 2
        ys = sorted((y_in, y_in + side * d))
        for a, c in wall_segments(b, y_wall):
            a, c = a + GAP, c - GAP
            cuts = [(r[0] - GAP, r[2] + GAP) for r in existing if r[0] < c and a < r[2] and r[1] < ys[1] and ys[0] < r[3]]
            for u, v in pieces(a, c, cuts):
                out.append(((u, ys[0], v, ys[1]), STRIP_H))

    def along_outer(x_wall, side, ylims, d):
        x_in = x_wall + side * bw.T_EXT / 2
        xs = sorted((x_in, x_in + side * d))
        a, c = ylims[0] + GAP, ylims[1] - GAP
        cuts = [(r[1] - GAP, r[3] + GAP) for r in existing if r[1] < c and a < r[3] and r[0] < xs[1] and xs[0] < r[2]]
        for u, v in pieces(a, c, cuts):
            out.append(((xs[0], u, xs[1], v), STRIP_H))

    assert abs(depth['ward'] - STRIP_D) < 1e-9, depth
    along_h(bw.ROOM_S[1], +1, depth['ward'])       # hành lang khoa nam: tường buồng bệnh y 6,0
    along_h(bw.ROOM_N[0], -1, depth['ward'])       # hành lang khoa bắc: tường buồng bệnh y 25,8
    along_h(bw.MAIN[1], -1, depth['main'])         # hành lang chính: tường bắc y 17,4
    along_outer(0.0, +1, (bw.SUP_S[0], bw.SUP_N[1]), depth['cross'])     # hành lang ngang tây: tường ngoài x 0
    along_outer(bw.BX, -1, (bw.SUP_S[0], bw.SUP_N[1]), depth['cross'])   # hành lang ngang đông: tường ngoài x 84
    return out


def door_extensions(doors):
    """Đoạn tường nối dài để cửa 1,2 -> 0,9 m (buồng bệnh, phòng phụ trợ) và 1,4 -> 1,2 m (cửa hai cánh)."""
    out = []
    for y, a, c, kind in doors:
        w = c - a
        target = DOOR_TWO if kind == 'double' else DOOR_ONE
        if w <= target + 1e-6:
            continue
        if kind == 'double':
            d = (w - target) / 2
            out += [((a, y - T / 2, a + d, y + T / 2), bw.WALL_H), ((c - d, y - T / 2, c, y + T / 2), bw.WALL_H)]
        else:
            out.append(((c - (w - target), y - T / 2, c, y + T / 2), bw.WALL_H))
    return out


def parked(b, level, doors, solid_boxes, existing, strip_boxes):
    """Thiết bị đỗ (xe CART), các mức lồng nhau, đặt ở phía ĐỐI DIỆN dải tủ. Ô đỗ: giữa mỗi đoạn tường đặc phía khối phụ trợ
    của hai hành lang khoa, và mỗi 4 m dọc tường nam hành lang chính. L2 đặt xe ở các ô mà lối trống tại chỗ còn >= 1,2 m;
    L3 đặt thêm xe mỗi 1,5 m dọc các đoạn tường đặc đó (hàng xe dày) nếu lối trống >= 0,9 m (= một cửa), và giường đẩy (BED)
    dọc tường nam hành lang chính xen giữa các xe. Bỏ vật nếu không nằm trọn trên đoạn tường đặc (cách lỗ cửa / lỗ mở >= 0,4 m) hoặc đè vật khác."""
    out = []

    def try_h(x_c, y_wall, side, offset, size, clear_min, corridor):
        L, D, H = size
        y0 = y_wall + side * offset
        r = (x_c - L / 2, min(y0, y0 + side * D), x_c + L / 2, max(y0, y0 + side * D))
        if not any(a + 0.4 <= r[0] and r[2] <= c - 0.4 for a, c in wall_segments(b, y_wall)):
            return False             # chỉ đỗ dọc đoạn tường đặc, cách lỗ cửa / lỗ mở >= 0,4 m
        if overlap(r, existing + strip_boxes + [o[0] for o in out], 0.05):
            return False
        lo, hi = corridor
        blk = [q for q in existing + solid_boxes + [o[0] for o in out] + [r]
               if q[0] < r[2] and r[0] < q[2] and q[1] < hi and lo < q[3]]
        if free_width(lo, hi, blk) < clear_min - 1e-6:
            return False
        out.append((r, H))
        return True

    wards = ((bw.SUP_S[0], -1, bw.COR_S), (bw.SUP_N[1], +1, bw.COR_N))
    for lv in range(2, level + 1):
        cm = CLEAR_MIN[lv]
        for y_sup, s_sup, cor in wards:
            for a, c in wall_segments(b, y_sup):
                try_h((a + c) / 2, y_sup, s_sup, T / 2, CART, cm, cor)
        for x in np.arange(4.0, bw.BX - 2.0, 4.0):
            try_h(float(x), bw.MAIN[0], +1, T / 2, CART, cm, bw.MAIN)
        if lv == 3:                  # hàng xe dày: mỗi 1,5 m dọc đoạn tường đặc phía khối phụ trợ; giường đẩy ở hành lang chính
            for y_sup, s_sup, cor in wards:
                for a, c in wall_segments(b, y_sup):
                    for x in np.arange(a + 0.4 + CART[0] / 2, c - 0.4 - CART[0] / 2 + 1e-9, 1.5):
                        try_h(float(x), y_sup, s_sup, T / 2, CART, cm, cor)
            for x in np.arange(6.0, bw.BX - 2.0, 4.0):
                try_h(float(x), bw.MAIN[0], +1, T / 2, BED, cm, bw.MAIN)
    return out


def free_width(lo, hi, boxes):
    """Bề rộng khoảng trống liên tục lớn nhất theo y trong [lo, hi] sau khi trừ các hộp (chiếu lên trục y)."""
    iv = sorted((max(lo, b[1]), min(hi, b[3])) for b in boxes if b[3] > lo and b[1] < hi)
    best, cur = 0.0, lo
    for a, c in iv:
        best = max(best, a - cur)
        cur = max(cur, c)
    return max(best, hi - cur)


def sdf_boxes(adds, name):
    out = [f'    <model name="{name}"><static>true</static><link name="l">']
    for k, ((x0, y0, x1, y1), h) in enumerate(adds):
        geo = f'<geometry><box><size>{x1 - x0:.3f} {y1 - y0:.3f} {h}</size></box></geometry>'
        pose = f'<pose>{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {h / 2} 0 0 0</pose>'
        out.append(f'      <collision name="c{k}">{pose}{geo}</collision>')
        out.append(f'      <visual name="v{k}">{pose}{geo}<material><ambient>0.55 0.62 0.70 1</ambient>'
                   f'<diffuse>0.55 0.62 0.70 1</diffuse></material></visual>')
    out.append('    </link></model>')
    return '\n'.join(out)


def write_map(base_yaml, occ_extra, out_yaml):
    import yaml
    meta = yaml.safe_load(open(base_yaml))
    img = np.array(Image.open(Path(base_yaml).parent / meta['image']))
    assert img.shape == occ_extra.shape and meta['resolution'] == bw.RES and list(meta['origin'][:2]) == [bw.OX, bw.OY]
    img = img.copy()
    img[occ_extra] = 0
    Image.fromarray(img).save(out_yaml.with_suffix('.pgm'))
    meta['image'] = out_yaml.with_suffix('.pgm').name
    yaml.safe_dump(meta, open(out_yaml, 'w'), sort_keys=False)


def main():
    OUT.mkdir(exist_ok=True)
    b, doors = build_l0()
    world0 = (HERE / 'world' / 'hospital3.world').read_text(encoding='utf-8')
    assert bw.world_sdf(b) == world0, 'thế giới L0 dựng lại không trùng hospital3.world'
    existing = item_boxes(b)
    solid = [tuple(w) for w in b.walls] + [tuple(x) for x in b.blocks]
    l1 = strips(b, existing) + door_extensions(doors)
    adds = {0: [], 1: l1}
    for lv in (2, 3):
        adds[lv] = l1 + parked(b, lv, doors, solid + [a[0] for a in l1], existing, [a[0] for a in l1])
    prm = params()
    ds = d_safe(prm)
    lines = ['# B1: kiểm tra bốn mức bố cục (sinh bởi build_world_b1.py)', '',
             f'd_safe = {ds} m. Vùng đi được = ô cách vật cản >= d_safe trên bản đồ thí nghiệm của mức.', '',
             '| mức | hộp thêm | dải tủ | tường nối cửa | xe | giường đẩy | ô trống (m²) | vùng d_safe lớn nhất (m², % ) | số vùng |',
             '|---|---|---|---|---|---|---|---|---|']
    for lv in range(4):
        a = adds[lv]
        occ = bw.raster([r for r, _ in a]) if a else np.zeros((bw.H, bw.W), bool)
        write_map(HERE / 'maps' / 'hospital3.yaml', occ, OUT / f'L{lv}.yaml')
        write_map(HERE / 'maps' / 'hospital3_loc.yaml', occ, OUT / f'L{lv}_loc.yaml')
        world = world0.replace('  </world>', sdf_boxes(a, f'b1_L{lv}') + '\n  </world>') if a else world0
        (OUT / f'L{lv}.world').write_text(world, encoding='utf-8')
        json.dump([{'box': [round(v, 3) for v in r], 'h': h} for r, h in a], open(OUT / f'L{lv}_them.json', 'w'), indent=0)
        gm = GridMap(OUT / f'L{lv}.yaml')
        lab, n = ndimage.label(gm.edt >= ds, structure=np.ones((3, 3)))
        sz = np.bincount(lab.ravel())[1:] * bw.RES ** 2
        n_strip = sum(1 for r, h in a if h == STRIP_H)
        n_ext = sum(1 for r, h in a if h == bw.WALL_H)
        n_cart = sum(1 for r, h in a if h == CART[2] and abs((r[2] - r[0]) - CART[0]) < 1e-6)
        n_bed = sum(1 for r, h in a if h == BED[2] and abs((r[2] - r[0]) - BED[0]) < 1e-6)
        lines.append(f'| L{lv} | {len(a)} | {n_strip} | {n_ext} | {n_cart} | {n_bed} | {(~gm.occ).sum() * bw.RES ** 2:.0f} | '
                     f'{sz.max():.0f} ({sz.max() / sz.sum() * 100:.1f}%) | {n} |')
        img = np.stack([np.where(gm.occ, 40, 235)] * 3, -1).astype(np.uint8)
        img[occ] = (200, 60, 60)
        img[(gm.edt >= ds) & (lab != (np.argmax(np.bincount(lab.ravel())[1:]) + 1))] = (240, 200, 0)
        Image.fromarray(img).save(OUT / f'b1_L{lv}.png')
    text = '\n'.join(lines) + '\n'
    (OUT / 'b1_kiem_tra.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
