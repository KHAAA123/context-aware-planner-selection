#!/usr/bin/env python3
"""Tạo bản đồ AWS Hospital World tự động từ LiDAR ở vị trí BIẾT CHÍNH XÁC (thay cho quét SLAM lái tay).

Quét tay có hai lỗi khó sửa sau: robot chúi khi tăng/giảm tốc nên tia LiDAR chạm sàn thành vật cản ảo,
và SLAM trôi vị trí. Ở đây robot được dịch chuyển (gz model) tới từng điểm của một lưới phủ vùng trống,
đứng yên, thẳng, rồi mới lấy một lần quét; vị trí lấy từ /odom (diff_drive của Gazebo xuất pose thật
trong khung world). Mỗi tia: các ô trên đường tia -> lượt "trống", ô cuối (nếu chạm) -> lượt "vật cản".
Ô là vật cản nếu hits * L_OCC > misses * L_FREE (log-odds), trống nếu có lượt mà không là vật cản.

Cần Gazebo đang chạy, không SLAM, không ai gửi /cmd_vel:
    ros2 launch launch/mapping.launch.py gui:=false rviz:=false slam:=false
    python3 scripts/auto_map.py [--seed-map maps/hospital_raw.yaml] [--spacing 1.0]
Bản đồ khung world, cùng origin/kích thước với bản đồ gợi ý; sau đó chạy scripts/clean_map.py.
"""
import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from scipy import ndimage
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GridMap, rel, save_map  # noqa: E402

L_OCC, L_FREE = 0.85, 0.4
SCAN_X = -0.064                  # base_scan so với base_footprint (model.sdf TurtleBot3 Waffle)
SETTLE_S = 0.6                   # giây mô phỏng chờ robot ổn định sau khi dịch chuyển
MAX_TILT = 0.02                  # rad: bỏ lần quét nếu robot còn nghiêng


def grid_points(seed, spacing, clearance):
    """Điểm lưới cách nhau `spacing` trong vùng trống của bản đồ gợi ý, cách vật cản >= clearance."""
    edt = ndimage.distance_transform_edt(seed.free) * seed.res   # chỉ trong vùng đã thấy trống (không ra ngoài toà nhà)
    step = max(1, int(round(spacing / seed.res)))
    rr, cc = np.mgrid[step // 2:seed.h:step, step // 2:seed.w:step]
    rr, cc = rr.ravel(), cc.ravel()
    ok = edt[rr, cc] >= clearance
    xs, ys = seed.cells_to_world(rr[ok], cc[ok])
    return list(zip(xs.tolist(), ys.tolist()))


def integrate_scan(g, hits, miss, scan, sx, sy, yaw):
    """Cộng một LaserScan (gốc tia tại (sx, sy), hướng yaw) vào lưới đếm: ô trên đường tia -> miss, ô chạm -> hits."""
    r = np.asarray(scan.ranges, dtype=np.float64)
    ang = yaw + scan.angle_min + scan.angle_increment * np.arange(r.size)
    hit = np.isfinite(r) & (r >= scan.range_min) & (r < scan.range_max)
    reach = np.where(hit, r, scan.range_max)
    # ô trên đường tia (bước nửa ô, dừng trước điểm chạm nửa ô)
    t = np.arange(0.0, scan.range_max, g.res / 2)
    tt = t[None, :]
    keep = tt < (reach[:, None] - g.res / 2)
    px = sx + tt * np.cos(ang)[:, None]
    py = sy + tt * np.sin(ang)[:, None]
    cc = np.floor((px[keep] - g.ox) / g.res).astype(int)
    rr = g.h - 1 - np.floor((py[keep] - g.oy) / g.res).astype(int)
    ok = (rr >= 0) & (rr < g.h) & (cc >= 0) & (cc < g.w)
    cells = np.unique(rr[ok] * g.w + cc[ok])                     # mỗi ô tối đa một lượt mỗi lần quét
    np.add.at(miss.ravel(), cells, 1)
    hx = sx + r[hit] * np.cos(ang[hit])
    hy = sy + r[hit] * np.sin(ang[hit])
    cc = np.floor((hx - g.ox) / g.res).astype(int)
    rr = g.h - 1 - np.floor((hy - g.oy) / g.res).astype(int)
    ok = (rr >= 0) & (rr < g.h) & (cc >= 0) & (cc < g.w)
    np.add.at(hits.ravel(), np.unique(rr[ok] * g.w + cc[ok]), 1)


class AutoMapper:
    def __init__(self, seed):
        rclpy.init()
        self.node = rclpy.create_node('auto_map', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.scan = self.odom = None
        self.node.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m), 10)
        self.node.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'odom', m), 10)
        self.g = seed
        self.hits = np.zeros((seed.h, seed.w), np.int32)
        self.miss = np.zeros((seed.h, seed.w), np.int32)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def spin_until(self, cond, timeout):
        t0 = time.monotonic()
        while not cond():
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if time.monotonic() - t0 > timeout:
                return False
        return True

    def teleport(self, x, y):
        subprocess.run(['gz', 'model', '-m', 'tb3', '-x', f'{x:.3f}', '-y', f'{y:.3f}', '-z', '0.01',
                        '-R', '0', '-P', '0', '-Y', '0'], check=True, capture_output=True)

    def capture(self, x, y):
        """Dịch chuyển tới (x, y), chờ ổn định, trả về (scan, x, y, yaw) hoặc None nếu không đạt."""
        self.teleport(x, y)
        t_tp = self.now()
        if not self.spin_until(lambda: self.now() - t_tp >= SETTLE_S, 10):
            return None
        t_req = self.now()
        self.scan = self.odom = None
        if not self.spin_until(lambda: self.scan is not None and self.odom is not None
                               and stamp(self.scan) > t_req and stamp(self.odom) > t_req, 10):
            return None
        p, q = self.odom.pose.pose.position, self.odom.pose.pose.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if abs(roll) > MAX_TILT or abs(pitch) > MAX_TILT or math.hypot(p.x - x, p.y - y) > 0.05:
            return None
        return self.scan, p.x, p.y, yaw

    def integrate(self, scan, x, y, yaw):
        integrate_scan(self.g, self.hits, self.miss, scan,
                       x + SCAN_X * math.cos(yaw), y + SCAN_X * math.sin(yaw), yaw)

    def result(self):
        occ = self.hits * L_OCC > self.miss * L_FREE
        free = (self.miss > 0) & ~occ
        return free, occ


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed-map', default='maps/hospital_raw.yaml',
                    help='bản đồ gợi ý: chỉ để đặt lưới điểm và khung lưới (origin, kích thước)')
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--clearance', type=float, default=0.30)
    ap.add_argument('--out', default='maps/hospital_auto_raw.yaml')
    args = ap.parse_args()

    seed = GridMap(args.seed_map)
    pts = grid_points(seed, args.spacing, args.clearance)
    m = AutoMapper(seed)
    if not m.spin_until(lambda: m.scan is not None and m.odom is not None, 30):
        sys.exit('Không nhận được /scan hoặc /odom: Gazebo đã chạy chưa?')
    print(f'{len(pts)} điểm lưới, bước {args.spacing} m')
    used = skipped = 0
    t0 = time.monotonic()
    for i, (x, y) in enumerate(pts):
        got = m.capture(x, y)
        if got is None:
            skipped += 1
        else:
            m.integrate(*got)
            used += 1
        if (i + 1) % 50 == 0:
            el = time.monotonic() - t0
            print(f'  {i + 1}/{len(pts)}  dùng {used}, bỏ {skipped}, còn ~{el / (i + 1) * (len(pts) - i - 1) / 60:.0f} phút',
                  flush=True)
    free, occ = m.result()
    out = save_map(free, occ, seed.meta, args.out)
    np.savez_compressed(rel(args.out).with_suffix('.counts.npz'), hits=m.hits, miss=m.miss,
                        points=np.array(pts))
    print(f'Xong: dùng {used}/{len(pts)} điểm -> {out}')
    print(f'  trống {free.sum() * seed.res ** 2:.1f} m², vật cản {int(occ.sum())} ô')
    m.teleport(0.0, -3.0)


if __name__ == '__main__':
    main()
