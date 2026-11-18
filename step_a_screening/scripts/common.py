"""Hàm dùng chung cho các script Bước A: đọc tham số, bản đồ lưới, file cặp điểm và file kết quả."""
import csv
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW_FIELDS = ['config', 'pair_id', 'planner', 'impl', 'found', 't_server_ms', 't_client_ms', 'n_poses', 'path_file']
PAIR_FIELDS = ['group', 'pair_id', 'sx', 'sy', 'syaw', 'gx', 'gy', 'gyaw']
EIGHT = np.ones((3, 3), dtype=bool)


def rel(path):
    """Đường dẫn tương đối được tính từ thư mục step_a_screening/."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_yaml(path):
    with open(rel(path), encoding='utf-8') as f:
        return yaml.safe_load(f)


def params(path=None):
    return load_yaml(path or 'config/frozen_params.yaml')


def scenarios(path=None):
    return load_yaml(path or 'config/scenarios.yaml')


def d_safe(prm):
    return prm['robot']['inscribed_radius_m'] + prm['safety']['margin_m']


class GridMap:
    """Bản đồ occupancy theo chuẩn map_server. Ô chưa biết được coi là vật cản (bảo thủ).

    edt[r, c] = khoảng cách (m) từ tâm ô tới tâm ô không-trống gần nhất.
    Giả định origin yaw = 0 (đúng với bản đồ do slam_toolbox lưu).
    """

    def __init__(self, yaml_path):
        self.yaml_path = rel(yaml_path)
        self.meta = load_yaml(self.yaml_path)
        img = np.asarray(Image.open(self.yaml_path.parent / self.meta['image']).convert('L'), dtype=np.float64)
        p = img / 255.0 if self.meta.get('negate', 0) else (255.0 - img) / 255.0
        self.occ = p > float(self.meta.get('occupied_thresh', 0.65))
        self.free = (p < float(self.meta.get('free_thresh', 0.25))) & ~self.occ
        self.res = float(self.meta['resolution'])
        self.ox, self.oy = float(self.meta['origin'][0]), float(self.meta['origin'][1])
        self.h, self.w = self.occ.shape
        self.edt = ndimage.distance_transform_edt(self.free) * self.res

    def world_to_cell(self, x, y):
        c = int(math.floor((x - self.ox) / self.res))
        r = self.h - 1 - int(math.floor((y - self.oy) / self.res))
        return r, c

    def cells_to_world(self, rr, cc):
        rr, cc = np.asarray(rr), np.asarray(cc)
        return self.ox + (cc + 0.5) * self.res, self.oy + (self.h - 1 - rr + 0.5) * self.res

    def inside(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def clearance(self, xs, ys):
        """Khoảng hở (m) tại các điểm thế giới; điểm ngoài bản đồ trả về 0."""
        xs, ys = np.atleast_1d(xs), np.atleast_1d(ys)
        cc = np.floor((xs - self.ox) / self.res).astype(int)
        rr = self.h - 1 - np.floor((ys - self.oy) / self.res).astype(int)
        ok = (rr >= 0) & (rr < self.h) & (cc >= 0) & (cc < self.w)
        out = np.zeros(xs.shape)
        out[ok] = self.edt[rr[ok], cc[ok]]
        return out

    def polygon_mask(self, polygons):
        """Mặt nạ các ô có tâm nằm trong ít nhất một đa giác (toạ độ mét)."""
        from matplotlib.path import Path as MplPath
        if not polygons:
            return np.zeros(self.occ.shape, dtype=bool)
        rr, cc = np.mgrid[0:self.h, 0:self.w]
        xs, ys = self.cells_to_world(rr.ravel(), cc.ravel())
        pts = np.column_stack([xs, ys])
        mask = np.zeros(len(pts), dtype=bool)
        for poly in polygons:
            mask |= MplPath(np.asarray(poly, dtype=float)).contains_points(pts)
        return mask.reshape(self.occ.shape)

    def rect_cells(self, cx, cy, length, width, yaw):
        """Các ô có tâm nằm trong hình chữ nhật xoay (length dọc theo yaw)."""
        half = 0.5 * math.hypot(length, width) + self.res
        r0, c0 = self.world_to_cell(cx - half, cy + half)
        r1, c1 = self.world_to_cell(cx + half, cy - half)
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, self.h - 1), min(c1, self.w - 1)
        if r1 < r0 or c1 < c0:
            return np.array([], int), np.array([], int)
        rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
        xs, ys = self.cells_to_world(rr, cc)
        dx, dy = xs - cx, ys - cy
        u = dx * math.cos(yaw) + dy * math.sin(yaw)
        v = -dx * math.sin(yaw) + dy * math.cos(yaw)
        inside = (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
        return rr[inside], cc[inside]


def passable_labels(edt, radius):
    """Gán nhãn các vùng liên thông nơi tâm robot (xấp xỉ hình tròn bán kính radius) đứng được."""
    labels, _ = ndimage.label(edt >= radius, structure=EIGHT)
    return labels


def save_map(free, occ, template_meta, out_yaml):
    """Ghi bản đồ trinary (.pgm + .yaml) cùng độ phân giải/origin với bản đồ gốc."""
    out_yaml = rel(out_yaml)
    img = np.full(free.shape, 205, dtype=np.uint8)
    img[free] = 254
    img[occ] = 0
    pgm = out_yaml.with_suffix('.pgm')
    Image.fromarray(img).save(pgm)
    meta = dict(template_meta)
    meta.update({'image': pgm.name, 'mode': 'trinary', 'negate': 0,
                 'occupied_thresh': 0.65, 'free_thresh': 0.196})   # 0.196: màu 205 vẫn là chưa biết khi nạp lại
    with open(out_yaml, 'w', encoding='utf-8') as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    return out_yaml


def read_pairs(path):
    with open(rel(path), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in ('sx', 'sy', 'syaw', 'gx', 'gy', 'gyaw'):
            row[k] = float(row[k])
        row['pair_id'] = int(row['pair_id'])
    return rows


def write_csv(path, fields, rows):
    path = rel(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def append_raw(path, row):
    path = rel(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def done_keys(path):
    """Các bộ (config, pair_id, planner) đã có trong raw.csv để chạy tiếp khi bị ngắt."""
    path = rel(path)
    if not path.exists():
        return set()
    with open(path, newline='', encoding='utf-8') as f:
        return {(r['config'], int(r['pair_id']), r['planner']) for r in csv.DictReader(f)}


def path_file(results, config, planner, pair_id):
    return Path(results) / 'paths' / config / planner / f'{pair_id:04d}.npy'


def run_offline(results, scen, name, make_planner, configs=None):
    """Chạy một planner Python (offline) trên mọi cặp của mọi cấu hình, ghi raw.csv và file đường.

    make_planner(gm) trả về đối tượng có plan(sx, sy, gx, gy) -> mảng (N, 2) toạ độ thế giới hoặc None.
    Thời gian chỉ để tham khảo: không so với các planner C++ của Nav2.
    """
    import time
    raw = Path(results) / 'raw.csv'
    done = done_keys(raw)
    for config, cfg in scen['configs'].items():
        if configs and config not in configs:
            continue
        pairs = [p for p in read_pairs(Path(results) / f'pairs_{cfg["pairs"]}.csv')
                 if (config, p['pair_id'], name) not in done]
        if not pairs:
            continue
        t0 = time.perf_counter()
        planner = make_planner(GridMap(cfg['map']))
        print(f'{config}: khởi tạo {name} {time.perf_counter() - t0:.1f} s')
        found = 0
        for p in pairs:
            t = time.perf_counter()
            path = planner.plan(p['sx'], p['sy'], p['gx'], p['gy'])
            t_ms = (time.perf_counter() - t) * 1e3
            pf = ''
            if path is not None:
                found += 1
                f = path_file(results, config, name, p['pair_id'])
                rel(f).parent.mkdir(parents=True, exist_ok=True)
                np.save(rel(f), path)
                pf = str(f)
            append_raw(raw, {'config': config, 'pair_id': p['pair_id'], 'planner': name, 'impl': 'python',
                             'found': int(path is not None), 't_server_ms': '', 't_client_ms': round(t_ms, 3),
                             'n_poses': 0 if path is None else len(path), 'path_file': pf})
        print(f'{config}: {name} tìm được {found}/{len(pairs)} đường')
