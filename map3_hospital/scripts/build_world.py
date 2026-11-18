#!/usr/bin/env python3
"""Bản đồ 3: tầng điều trị nội trú hai khoa, bố cục hành lang kép ("racetrack"), dựng bằng mã (không vẽ tay).

Căn cứ kích thước (ghi vào bài báo; số liệu TCVN lấy từ bản trích, cần đối chiếu bản gốc trước khi nộp):
  - TCVN 4470:2012 (Bệnh viện đa khoa - Tiêu chuẩn thiết kế) mục 6.1: hành lang giữa >= 2,4 m, >= 3,0 m nếu có
    vận chuyển cáng kết hợp chờ; hành lang bên >= 1,8 m; cao >= 2,7 m.
  - TCVN 9214:2012 (Phòng khám đa khoa khu vực - Tiêu chuẩn thiết kế) mục 6.2.3: cửa đi một cánh >= 0,9 m, hai cánh
    >= 1,2 m, cao >= 2,1 m (cửa buồng bệnh cho giường đẩy: 1,2 m); mục 6.2.2: hành lang giữa >= 2,4 m, >= 3,0 m nếu có
    giường đẩy kết hợp chỗ đợi, hành lang bên có giường đẩy >= 2,4 m. (24/10/2026: chỉ sửa chú thích — trước đây dẫn
    52TCN-CTYT 38:2005, có dấu hiệu hết hiệu lực; đã kiểm toàn văn TCVN 9214:2012. Mã và hình học không đổi.)
  - Bố cục hành lang kép: khối phụ trợ (trạm điều dưỡng, kho, thủ thuật) kẹp giữa hai hành lang, buồng bệnh ở
    hai phía ngoài (một trong các bố cục khoa nội trú phổ biến nhất, xem tổng quan Center for Health Design).
Kích thước tầng 84 x 31,8 m: 32 buồng bệnh 2 giường (4,5 x 6,0 m, khu vệ sinh trong buồng), 24 phòng phụ trợ,
4 trạm điều dưỡng mở, sảnh thang máy + chờ ở giữa, khoa dược (kho thuốc: nơi robot nhận hàng) và phòng họp.
Hành lang: hai hành lang khoa 2,4 m, hành lang chính 3,0 m, hai hành lang ngang đầu hồi 2,4 m, hai lối tắt 1,8 m.
Đồ đạc: mô hình Fuel đã dùng ở bản đồ 1 và 2 (giường, ghế, xe đẩy, tủ, người tĩnh...), đặt theo luật + seed cố
định 2026; mọi mô hình tĩnh. Cửa coi như mở (giống bản đồ 2).

Đầu ra:
  world/hospital3.world                  thế giới Gazebo Classic
  world/hospital3_rooms.json             vùng ngữ nghĩa (tên, chức năng, đa giác) cho phân tích sau
  maps/hospital3_seed.yaml/.pgm          trống = sàn - tường - khối đặc (nới 1 ô): đặt lưới điểm cho auto_map3d
  maps/hospital3_floor.npz               mặt nạ sàn (sàn trong nhà - giếng thang) cho floor_mask.py --floor-npz
  maps/hospital3_expected.png            ảnh dự kiến (tường + hộp bao đồ đạc trong dải cao robot) để kiểm tra nhanh

    python3 map3_hospital/scripts/model_footprints.py      # một lần: world/footprints.json
    python3 map3_hospital/scripts/build_world.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'step_a_screening' / 'scripts'))
from common import save_map  # noqa: E402

SEED = 2026
BX, BY = 84.0, 31.8                       # kích thước trong của tầng (m)
T_EXT, T_INT, WALL_H = 0.25, 0.15, 2.8
RES, OX, OY = 0.05, -1.0, -1.0
W, H = int(round((BX + 2) / RES)), int(round((BY + 2) / RES))
BAND = (0.03, 1.17)                       # dải cao thân robot (như auto_map3d.py), cho ảnh dự kiến

# các dải theo y (m)
ROOM_S, COR_S, SUP_S, MAIN, SUP_N, COR_N, ROOM_N = (0.0, 6.0), (6.0, 8.4), (8.4, 14.4), (14.4, 17.4), \
    (17.4, 23.4), (23.4, 25.8), (25.8, 31.8)
CORE = (36.0, 48.0)                       # sảnh giữa (khối phụ trợ) / khoa dược + phòng họp (dãy buồng)
CROSS_W, CROSS_E = (0.0, 2.4), (81.6, 84.0)                 # hành lang ngang đầu hồi
PASS_W, PASS_E = (17.1, 18.9), (65.1, 66.9)                 # lối tắt 1,8 m qua khối phụ trợ
LIFT = (38.5, 20.6, 45.5, 23.4)                             # khối giếng thang máy (đặc)
ROOM_W = 4.5
DOOR_ROOM = 1.2                           # cửa buồng bệnh (giường đẩy)
TOILET = (2.0, 1.9)                       # khu vệ sinh trong buồng (khối đặc, sát hành lang)


class Builder:
    def __init__(self, footprints):
        self.fp = footprints
        self.walls = []                   # (x0, y0, x1, y1) hộp tường cao WALL_H
        self.blocks = []                  # khối đặc (giếng thang, khu vệ sinh) (x0, y0, x1, y1)
        self.items = []                   # (model, name, x, y, yaw)
        self.rooms = []                   # vùng ngữ nghĩa
        self.doors = {}                   # {y tường ngang: [(a, b)]} khoảng hở cửa, để đồ hành lang không chắn cửa
        self.count = {}
        self.rng = np.random.default_rng(SEED)

    # ---------- tường ----------
    def hwall(self, y, x0, x1, gaps=(), t=T_INT):
        """Tường ngang tại y từ x0 tới x1, chừa các khoảng hở gaps [(a, b)]."""
        self.doors.setdefault(round(y, 3), []).extend(gaps)
        xs = [x0]
        for a, b in sorted(gaps):
            xs += [a, b]
        xs.append(x1)
        for a, b in zip(xs[::2], xs[1::2]):
            if b - a > 1e-6:
                self.walls.append((a, y - t / 2, b, y + t / 2))

    def vwall(self, x, y0, y1, gaps=(), t=T_INT):
        ys = [y0]
        for a, b in sorted(gaps):
            ys += [a, b]
        ys.append(y1)
        for a, b in zip(ys[::2], ys[1::2]):
            if b - a > 1e-6:
                self.walls.append((x - t / 2, a, x + t / 2, b))

    def room(self, name, kind, x0, y0, x1, y1):
        self.rooms.append({'name': name, 'kind': kind, 'polygon': [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})

    # ---------- đồ đạc ----------
    def put(self, model, cx, cy, yaw=0.0):
        """Đặt mô hình sao cho TÂM hộp bao (sau khi xoay yaw) nằm ở (cx, cy); trả về nửa kích thước theo x, y."""
        f = self.fp[model]
        lo, hi = np.array(f['min'][:2]), np.array(f['max'][:2])
        c = (lo + hi) / 2
        cs, sn = np.cos(yaw), np.sin(yaw)
        ox, oy = cx - (cs * c[0] - sn * c[1]), cy - (sn * c[0] + cs * c[1])
        k = self.count.get(model, 0)
        self.count[model] = k + 1
        self.items.append((model, f'{model}_{k}', round(ox, 3), round(oy, 3), round(yaw, 4)))
        half = (hi - lo) / 2
        return abs(cs) * half[0] + abs(sn) * half[1], abs(sn) * half[0] + abs(cs) * half[1]

    def size(self, model, yaw=0.0):
        f = self.fp[model]
        d = np.array(f['max'][:2]) - np.array(f['min'][:2])
        cs, sn = abs(np.cos(yaw)), abs(np.sin(yaw))
        return cs * d[0] + sn * d[1], sn * d[0] + cs * d[1]

    def against(self, model, x, wall_y, side, yaw=0.0, gap=0.05, margin=0.4):
        """Đặt sát tường ngang wall_y (side=+1 phía trên, -1 phía dưới) nếu không chắn cửa nào trên tường đó."""
        sx, sy = self.size(model, yaw)
        if any(a - margin < x + sx / 2 and x - sx / 2 < c + margin for a, c in self.doors.get(round(wall_y, 3), [])):
            return False
        self.put(model, x, wall_y + side * (T_INT / 2 + gap + sy / 2), yaw)
        return True

    def choice(self, seq):
        return seq[int(self.rng.integers(len(seq)))]


def build(b):
    # ---------- vỏ ngoài ----------
    b.hwall(0.0, -T_EXT / 2, BX + T_EXT / 2, t=T_EXT)
    b.hwall(BY, -T_EXT / 2, BX + T_EXT / 2, t=T_EXT)
    b.vwall(0.0, 0.0, BY, t=T_EXT)
    b.vwall(BX, 0.0, BY, t=T_EXT)

    # ---------- dãy buồng bệnh (nam: y 0-6, bắc: y 25.8-31.8) ----------
    wings = [(0.0, CORE[0]), (CORE[1], BX)]
    for row, (ya, yb), y_cor in (('S', ROOM_S, ROOM_S[1]), ('N', ROOM_N, ROOM_N[0])):
        doors = []
        for wx0, wx1 in wings:
            n = int(round((wx1 - wx0) / ROOM_W))
            for i in range(n):
                x0, x1 = wx0 + i * ROOM_W, wx0 + (i + 1) * ROOM_W
                if i:
                    b.vwall(x0, ya, yb)
                doors.append((x0 + 0.35, x0 + 0.35 + DOOR_ROOM))
                patient_room(b, row, x0, x1, ya, yb)
        b.vwall(CORE[0], ya, yb)
        b.vwall(CORE[1], ya, yb)
        mid = (CORE[0] + CORE[1]) / 2
        doors.append((mid - 0.7, mid + 0.7))                     # khoa dược / phòng họp: cửa hai cánh 1,4 m
        b.hwall(y_cor, 0.0, BX, gaps=doors)
    pharmacy(b, CORE[0], ROOM_S[0], CORE[1], ROOM_S[1])
    meeting_room(b, CORE[0], ROOM_N[0], CORE[1], ROOM_N[1])

    # ---------- khối phụ trợ (hai dải giữa hai hành lang khoa và hành lang chính) ----------
    segs_w = [(CROSS_W[1], PASS_W[0]), (PASS_W[1], CORE[0])]
    segs_e = [(CORE[1], PASS_E[0]), (PASS_E[1], CROSS_E[0])]
    # chức năng theo thứ tự phòng (tây -> đông) trong mỗi dải; khoa đông là ảnh gương của khoa tây
    func_s = ['dirty', 'clean', 'treat', 'nurse', 'doctor', 'staff']
    func_n = ['oncall', 'equip', 'treat', 'nurse', 'office', 'dirty']
    for band, (ya, yb), y_ward, y_main in (('S', SUP_S, SUP_S[0], SUP_S[1]), ('N', SUP_N, SUP_N[1], SUP_N[0])):
        funcs = func_s if band == 'S' else func_n
        gaps_ward, gaps_main = [CROSS_W, PASS_W, PASS_E, CROSS_E], [CROSS_W, PASS_W, PASS_E, CROSS_E]
        rooms_w = split(segs_w[0], 3) + split(segs_w[1], 3)
        rooms_e = split(segs_e[0], 3) + split(segs_e[1], 3)
        layout = list(zip(rooms_w, funcs)) + list(zip(rooms_e, funcs[3:][::-1] + funcs[:3][::-1]))
        for (x0, x1), f in layout:
            gw, gm = support_room(b, band, f, x0, x1, ya, yb, y_ward, y_main)
            gaps_ward += gw
            gaps_main += gm
        # vách giữa các phòng và hai bên lối tắt / hành lang ngang / sảnh
        for x in sorted({x for (x0, x1), _ in layout for x in (x0, x1)}):
            b.vwall(x, ya, yb)
        # sảnh giữa: phía nam mở hẳn ra hành lang khoa; phía bắc hai lối 2,5 m hai bên khối thang máy
        if band == 'S':
            gaps_ward.append(CORE)
        else:
            gaps_ward += [(CORE[0], LIFT[0]), (LIFT[2], CORE[1])]
        gaps_main.append(CORE)
        b.hwall(y_ward, 0.0, BX, gaps=merge(gaps_ward))
        b.hwall(y_main, 0.0, BX, gaps=merge(gaps_main))
    b.blocks.append(LIFT)
    b.room('thang_may', 'lift', *LIFT)
    lobby(b)
    corridors(b)


def split(seg, n):
    a, c = seg
    w = (c - a) / n
    return [(a + i * w, a + (i + 1) * w) for i in range(n)]


def merge(gaps):
    out = []
    for a, c in sorted(gaps):
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], c))
        else:
            out.append((a, c))
    return out


def patient_room(b, row, x0, x1, ya, yb):
    """Buồng 2 giường: đầu giường sát tường ngoài, khu vệ sinh ở góc sát hành lang (phía không có cửa)."""
    pi2 = np.pi / 2
    s = 1 if row == 'S' else -1                     # hướng từ tường ngoài vào hành lang
    y_out, y_cor = (ya, yb) if row == 'S' else (yb, ya)
    b.room(f'buong_{row}_{x0:04.1f}', 'patient_room', x0, ya, x1, yb)
    ty = (y_cor - s * TOILET[1], y_cor)
    b.blocks.append((x1 - T_INT / 2 - TOILET[0], min(ty), x1 - T_INT / 2, max(ty)))
    for k, bx in enumerate((x0 + 0.95, x0 + 3.40)):
        bed = b.choice(['MalePatientBed', 'ElderLadyPatient', 'ElderMalePatient', 'MalePatientBed', 'CGMClassic'])
        _, ly = b.size(bed, pi2)
        by = y_out + s * (T_EXT / 2 + 0.05 + ly / 2)
        b.put(bed, bx, by, pi2 if s > 0 else -pi2)
        tx = bx + (0.85 if k == 0 else -0.85)
        b.put('BedsideTable', tx, y_out + s * (T_EXT / 2 + 0.05 + 0.25), 0.0)
        r = b.rng.random()
        ex = x0 + (2.17 if k == 0 else 4.12)            # giữa hai giường / bên phải giường 2 (không sát vách)
        if r < 0.35:
            b.put('IVStand', ex, y_out + s * 1.6)
        elif r < 0.55:
            b.put(b.choice(['FemaleVisitorSit', 'MaleVisitorSit', 'Chair']), ex, y_out + s * 1.9,
                  0.0 if k == 0 else np.pi)
    if b.rng.random() < 0.3:
        b.put(b.choice(['PatientWheelChair', 'BPCart', 'Chair']), x0 + 2.2, y_out + s * 3.1, b.rng.uniform(-0.5, 0.5))


def support_room(b, band, f, x0, x1, ya, yb, y_ward, y_main):
    """Phòng phụ trợ; trả về (khoảng hở trên tường hành lang khoa, khoảng hở trên tường hành lang chính)."""
    cx, w = (x0 + x1) / 2, x1 - x0
    s = 1 if band == 'S' else -1                    # từ hành lang khoa đi vào phòng: +y ở dải nam, -y ở dải bắc
    yw_in, ym_in = y_ward + s * (T_INT / 2 + 0.05), y_main - s * (T_INT / 2 + 0.05)
    names = {'dirty': 'kho_ban', 'clean': 'kho_sach', 'treat': 'thu_thuat', 'nurse': 'tram_dieu_duong',
             'doctor': 'phong_bac_si', 'staff': 'phong_nhan_vien', 'oncall': 'phong_truc', 'equip': 'kho_thiet_bi',
             'office': 'hanh_chinh_khoa'}
    b.room(f'{names[f]}_{band}_{x0:04.1f}', f, x0, ya, x1, yb)
    one, two = 0.9, 1.2
    if f == 'nurse':                                # trạm điều dưỡng mở ra hành lang khoa, cửa sau ra hành lang chính
        b.put('NurseTable', cx, yw_in + s * 1.6, 0.0)
        b.put('OfficeChairBlack', cx - 0.6, yw_in + s * 2.4, np.pi if s > 0 else 0.0)
        b.put('OfficeChairGrey', cx + 0.6, yw_in + s * 2.4, np.pi if s > 0 else 0.0)
        b.put('MonitorAndKeyboard', cx + 0.9, yw_in + s * 1.6, 0.0)
        b.put('MetalCabinet', x0 + 1.0, ym_in - s * 0.3, 0.0)
        b.put('Nurse', cx + 1.6, yw_in + s * 0.9, 0.0)
        return [(cx - 2.0, cx + 2.0)], [(x1 - 1.4, x1 - 1.4 + one)]
    if f in ('dirty',):
        b.put('MopCart2', x0 + 0.8, ym_in - s * 0.6)
        b.put('KitchenSink', x1 - 0.6, ym_in - s * 0.45)
        b.put('LitterBin', x1 - 0.5, yw_in + s * 1.2)
        return [(cx - one / 2, cx + one / 2)], []
    if f == 'clean':
        b.put('StorageRack', x0 + 0.9, ym_in - s * 0.45, 0.0)
        b.put('StorageRack', x0 + 0.9, yw_in + s * 0.45, 0.0)
        b.put('StorageRackCovered', x1 - 0.9, yw_in + s * 0.45, 0.0)
        b.put('MetalCabinet', x1 - 0.6, yw_in + s * 2.0, pi_half(s))
        return [], [(cx - two / 2, cx + two / 2)]
    if f == 'treat':
        b.put('AdjTable', cx, yw_in + s * 3.0, 0.0)
        b.put(b.choice(['InstrumentCart1', 'InstrumentCart2']), cx + 1.4, yw_in + s * 3.0)
        b.put('IVStand', cx - 1.3, yw_in + s * 3.0)
        b.put(b.choice(['BPCart', 'BloodPressureMonitor']), x0 + 0.6, ym_in - s * 0.5)
        b.put('SurgicalTrolley', x1 - 0.7, ym_in - s * 0.4, 0.0)
        return [(cx - two / 2, cx + two / 2)], []
    if f in ('doctor', 'office'):
        b.put('Table', cx, yw_in + s * 3.2, 0.0)
        b.put('DeskChair', cx - 0.4, yw_in + s * 2.4, 0.0)
        b.put('OfficeChairGrey', cx + 0.4, yw_in + s * 4.0, np.pi)
        b.put('MonitorAndKeyboard', cx, yw_in + s * 3.2, 0.0)
        b.put('MetalCabinet', x0 + 0.6, yw_in + s * 0.45, 0.0)
        return [], [(cx - one / 2, cx + one / 2)]
    if f == 'staff':
        b.put('MainTable', cx, yw_in + s * 3.0, 0.0)
        for dx in (-0.7, 0.7):
            b.put('Chair', cx + dx, yw_in + s * 2.15, 0.0)
            b.put('Chair', cx + dx, yw_in + s * 3.85, np.pi)
        b.put('KitchenSink', x1 - 0.6, ym_in - s * 0.45)
        return [(cx - one / 2, cx + one / 2)], []
    if f == 'oncall':
        b.put('Table', x0 + 1.4, ym_in - s * 0.6, 0.0)
        b.put('Chair', x0 + 1.4, ym_in - s * 1.3, 0.0)
        b.put('MetalCabinet', x1 - 0.6, ym_in - s * 0.3, 0.0)
        return [(cx - one / 2, cx + one / 2)], []
    if f == 'equip':
        b.put('TrolleyBed', x0 + 1.3, yw_in + s * 0.5, 0.0)
        b.put('PatientWheelChair', x0 + 0.6, (ya + yb) / 2, 0.0)
        b.put('PatientWheelChair', x0 + 1.4, (ya + yb) / 2, 0.0)
        b.put(b.choice(['XRayMachine', 'ParkingTrolleyMax']), x1 - 1.3, yw_in + s * 1.0, 0.0)
        return [], [(cx - two / 2, cx + two / 2)]
    raise ValueError(f)


def pi_half(s):
    return np.pi / 2 if s > 0 else -np.pi / 2


def pharmacy(b, x0, y0, x1, y1):
    """Khoa dược / kho thuốc: nơi robot nhận thuốc (gốc của các chuyến giao)."""
    b.room('khoa_duoc', 'pharmacy', x0, y0, x1, y1)
    for x in (x0 + 0.9, x0 + 2.3, x0 + 3.7, x1 - 3.7, x1 - 2.3, x1 - 0.9):
        b.put('StorageRack', x, y0 + T_EXT / 2 + 0.45, 0.0)
    for y in (y0 + 2.2, y0 + 3.6):
        b.put('MetalCabinet', x0 + 0.35, y, np.pi / 2)
        b.put('StorageRackCovered', x1 - 0.5, y, np.pi / 2)
    b.put('MainTable', (x0 + x1) / 2, y0 + 3.0, 0.0)
    b.put('Scrubs', (x0 + x1) / 2 + 1.6, y0 + 4.0, 0.0)
    b.put('InstrumentCart2', (x0 + x1) / 2 - 1.8, y0 + 4.2, 0.0)


def meeting_room(b, x0, y0, x1, y1):
    b.room('phong_hop', 'meeting', x0, y0, x1, y1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.6
    b.put('MainTable', cx - 1.25, cy, 0.0)
    b.put('MainTable', cx + 1.25, cy, 0.0)
    for dx in (-2.0, -0.7, 0.7, 2.0):
        b.put('Chair', cx + dx, cy - 0.85, 0.0)
        b.put('Chair', cx + dx, cy + 0.85, np.pi)


def lobby(b):
    """Sảnh giữa: ghế chờ, quầy thông tin, máy bán hàng, người chờ."""
    x0, x1 = CORE
    b.room('sanh_cho', 'lobby', x0, SUP_S[0], x1, SUP_N[1])
    pi2 = np.pi / 2
    for y in (9.9, 12.3):
        for k in range(3):
            b.put(b.choice(['PotatoChipChair', 'WhiteChipChair']), 39.0 + k * 2.6, y, pi2)
    for x, y, m in ((39.3, 10.5, 'MaleVisitorSit'), (41.9, 12.9, 'FemaleVisitorSit'), (44.5, 10.5, 'PatientFSit'),
                    (44.5, 12.9, 'VisitorKidSit')):
        b.put(m, x, y, 0.0 if y < 12 else np.pi)
    b.put('NurseDesk', 42.0, 19.2, 0.0)
    b.put('Nurse', 42.0, 20.1, np.pi)
    b.put('VendingMachine', x1 - 0.45, 9.3, np.pi)
    b.put('VendingMachine', x1 - 0.45, 10.3, np.pi)
    b.put('LitterBin', x0 + 0.4, 9.0)
    b.put('MaleVisitorOnPhone', 37.4, 13.5, 0.3)


def corridors(b):
    """Đồ đạc dọc hành lang (xe lăn, giường đẩy, xe vệ sinh, ghế chờ, người đứng) - không chặn cửa, chừa >= 1,4 m."""
    pi2 = np.pi / 2
    rng = b.rng
    # hành lang khoa: sát tường phía buồng bệnh, giữa hai cửa buồng (đoạn tường đặc dài 3,3 m)
    for y_wall, s in ((COR_S[0], 1), (COR_N[1], -1)):
        for wx0, wx1 in ((0.0, CORE[0]), (CORE[1], BX)):
            for i in range(int(round((wx1 - wx0) / ROOM_W))):
                r = rng.random()
                x = wx0 + i * ROOM_W + 3.1
                if r < 0.18:
                    b.against('PatientWheelChair', x, y_wall, s, pi2)
                elif r < 0.30:
                    b.against('TrolleyBed', x, y_wall, s, 0.0)
                elif r < 0.40:
                    b.against(b.choice(['MopCart3', 'BPCart', 'IVStand']), x, y_wall, s)
                elif r < 0.55:
                    b.against(b.choice(['Nurse', 'Scrubs', 'FemaleVisitor', 'MaleVisitorOnPhone', 'OpScrubs']),
                              x, y_wall, s, 0.0, gap=0.25)
    # hành lang chính: ghế chờ sát tường nam, giường đẩy có bệnh nhân / xe lăn / người sát tường bắc (lùi 1 m nếu
    # vướng cửa, tối đa 3 lần)
    for xs, y_wall, s, models, yaw in (((8.0, 28.0, 56.0, 76.0), MAIN[0], 1, ['WhiteChipChair'], pi2),
                                       ((12.0, 32.0, 52.0, 72.0), MAIN[1], -1,
                                        ['TrolleyBedPatient', 'PatientWheelChair', 'Scrubs'], 0.0)):
        for x in xs:
            m = b.choice(models)
            for dx in (0.0, 1.0, 2.0, 3.0):
                if b.against(m, x + dx, y_wall, s, yaw):
                    break
    # hành lang ngang đầu hồi: một xe sát tường ngoài
    b.put(b.choice(['PatientWheelChair', 'MopCart3']), 0.125 + 0.05 + 0.33, 11.0, 0.0)
    b.put(b.choice(['PatientWheelChair', 'MopCart3']), BX - 0.125 - 0.05 - 0.33, 20.0, 0.0)


# ---------- xuất ----------
def world_sdf(b):
    out = ['<?xml version="1.0" ?>', '<sdf version="1.6">', '  <world name="hospital3">',
           '    <physics default="0" name="default_physics" type="ode">',
           '      <max_step_size>0.001</max_step_size>', '      <real_time_factor>1</real_time_factor>',
           '      <real_time_update_rate>1000</real_time_update_rate>', '    </physics>',
           '    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.4 0.4 0.4 1</background>'
           '<shadows>false</shadows></scene>',
           '    <include><uri>model://sun</uri></include>',
           '    <model name="hospital3_floor"><static>true</static><link name="floor">',
           f'      <pose>{BX / 2} {BY / 2} -0.05 0 0 0</pose>',
           f'      <collision name="c"><geometry><box><size>{BX + 0.5} {BY + 0.5} 0.1</size></box></geometry>'
           '<surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision>',
           f'      <visual name="v"><geometry><box><size>{BX + 0.5} {BY + 0.5} 0.1</size></box></geometry>'
           '<material><ambient>0.75 0.75 0.72 1</ambient><diffuse>0.75 0.75 0.72 1</diffuse></material></visual>',
           '    </link></model>',
           '    <model name="hospital3_walls"><static>true</static><link name="walls">']
    for k, (x0, y0, x1, y1, h, col) in enumerate([(*w, WALL_H, '0.92 0.92 0.88 1') for w in b.walls]
                                                 + [(*w, WALL_H, '0.80 0.84 0.90 1') for w in b.blocks]):
        geo = f'<geometry><box><size>{x1 - x0:.3f} {y1 - y0:.3f} {h}</size></box></geometry>'
        pose = f'<pose>{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {h / 2} 0 0 0</pose>'
        out.append(f'      <collision name="c{k}">{pose}{geo}</collision>')
        out.append(f'      <visual name="v{k}">{pose}{geo}<material><ambient>{col}</ambient>'
                   f'<diffuse>{col}</diffuse></material></visual>')
    out.append('    </link></model>')
    for model, name, x, y, yaw in b.items:
        out.append(f'    <include><uri>model://{model}</uri><name>{name}</name><static>true</static>'
                   f'<pose>{x} {y} 0 0 0 {yaw}</pose></include>')
    out += ['  </world>', '</sdf>', '']
    return '\n'.join(out)


def raster(rects):
    """Ô có tâm nằm trong ít nhất một hình chữ nhật (hàng 0 = trên cùng, như ảnh pgm)."""
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in rects:
        c0, c1 = int(np.ceil((x0 - OX) / RES - 0.5)), int(np.floor((x1 - OX) / RES - 0.5))
        r0, r1 = int(np.ceil((y0 - OY) / RES - 0.5)), int(np.floor((y1 - OY) / RES - 0.5))
        if c1 >= c0 and r1 >= r0:
            m[H - 1 - r1:H - r0, max(c0, 0):c1 + 1] = True
    return m


def item_rects(b):
    """Hộp bao trong dải cao robot của từng đồ đạc (xoay -> hộp bao trục) cho ảnh dự kiến."""
    rects = []
    for model, _, x, y, yaw in b.items:
        f = b.fp[model]
        if f['max'][2] < BAND[0] or f['min'][2] > BAND[1]:
            continue
        lo, hi = f['min'][:2], f['max'][:2]
        cs, sn = np.cos(yaw), np.sin(yaw)
        pts = np.array([[x + cs * px - sn * py, y + sn * px + cs * py] for px in (lo[0], hi[0]) for py in (lo[1], hi[1])])
        rects.append((*pts.min(0), *pts.max(0)))
    return rects


def main():
    fp = json.load(open(HERE / 'world' / 'footprints.json', encoding='utf-8'))
    b = Builder(fp)
    build(b)
    (HERE / 'world' / 'hospital3.world').write_text(world_sdf(b), encoding='utf-8')
    json.dump({'source': 'map3_hospital/scripts/build_world.py', 'seed': SEED, 'rooms': b.rooms},
              open(HERE / 'world' / 'hospital3_rooms.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    floor = raster([(0.0, 0.0, BX, BY)]) & ~raster([LIFT])
    solid = raster(b.walls) | raster(b.blocks)
    free = floor & ~ndimage.binary_dilation(solid, iterations=1)
    meta = {'resolution': RES, 'origin': [OX, OY, 0.0]}
    (HERE / 'maps').mkdir(exist_ok=True)
    save_map(free, ~free, meta, HERE / 'maps' / 'hospital3_seed.yaml')
    np.savez_compressed(HERE / 'maps' / 'hospital3_floor.npz', floor=floor, resolution=RES, origin=[OX, OY], shape=[H, W])
    occ = solid | raster(item_rects(b))
    img = np.full((H, W, 3), 255, np.uint8)
    img[floor] = (225, 232, 240)
    img[raster(item_rects(b))] = (200, 60, 60)
    img[solid] = (60, 60, 60)
    Image.fromarray(img).resize((W * 2, H * 2), Image.NEAREST).save(HERE / 'maps' / 'hospital3_expected.png')
    exp = floor & ~occ
    edt = ndimage.distance_transform_edt(exp) * RES
    lab, n = ndimage.label(edt >= 0.33, structure=np.ones((3, 3)))
    sz = np.bincount(lab.ravel())[1:] * RES ** 2
    a = RES ** 2
    print(f'{len(b.walls)} đoạn tường, {len(b.blocks)} khối đặc, {len(b.items)} mô hình, {len(b.rooms)} vùng')
    print(f'sàn {floor.sum() * a:.0f} m², trống gợi ý {free.sum() * a:.0f} m², trống dự kiến (trừ đồ đạc) {exp.sum() * a:.0f} m²')
    print(f'vùng tâm robot đi được (>= 0,33 m): {n} vùng, lớn nhất {sz.max():.0f} m² ({sz.max() / sz.sum() * 100:.1f}%)')
    people = sum(1 for m, *_ in b.items if m in ('Nurse', 'Scrubs', 'OpScrubs', 'FemaleVisitor', 'MaleVisitorOnPhone',
                                                  'FemaleVisitorSit', 'MaleVisitorSit', 'PatientFSit', 'VisitorKidSit',
                                                  'ElderLadyPatient', 'ElderMalePatient'))
    print(f'mô hình người (kể cả bệnh nhân trên giường): {people}')


if __name__ == '__main__':
    main()
