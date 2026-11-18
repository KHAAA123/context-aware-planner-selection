#!/usr/bin/env python3
"""Bản đồ v2: vật cản trong CẢ DẢI CAO của thân robot, không chỉ một lát cắt LiDAR.

Bản đồ v1 (auto_map.py) dùng LiDAR TurtleBot3 ở 0.13 m nên chỉ thấy vật ở độ cao đó (chân bàn, chân giường),
không thấy mặt bàn, khung giường. Robot thật cao 1.141 m, đáy thân cách sàn 0.03 m.

Ở đây một "cảm biến bản đồ" tĩnh (không thân, không vật lý) được dịch tới từng điểm lưới (như auto_map.py):
  - LiDAR 3D ở 0.60 m: 720 x 101 tia (0.5° ngang, 1° đứng), ngẩng/cúi ±50°, không nhiễu, tầm 10 m
      (--h-samples/--v-samples để giảm khi world nặng; mặc định là cấu hình của bản đồ 1).
      điểm chạm có z trong BAND = [0.03, 1.17] m  -> lượt vật cản của ô chiếu xuống (x, y);
      điểm chạm sàn (z < 0.02 m)                 -> bằng chứng ô trống.
  - LiDAR phẳng ở 0.355 m (độ cao quét của robot thật), 360°, 1440 tia: log-odds như auto_map.py
      -> bản đồ ĐỊNH VỊ cho AMCL ở Bước B (robot chỉ thấy lát cắt này); đường tia cũng là bằng chứng trống.
Bản đồ lập kế hoạch: vật cản nếu >= MIN_HITS tia 3D chạm trong dải; trống nếu có bằng chứng trống và không là
vật cản (vật cản luôn thắng); còn lại chưa biết -> clean_map.py.
Bỏ điểm lưới nếu > INSIDE_FRAC tia 3D chạm trong 0.15 m (cảm biến nằm trong đồ vật).

Kiểm chứng dữ liệu 3D: cảm biến 3D nặng nên Gazebo trả đám điểm của vị trí CŨ dù dấu thời gian mới hơn lúc
dịch chuyển (đã thấy khi thử: bản đồ đầy tường lặp và đường thẳng theo lưới). Vì vậy có thêm LiDAR phẳng nhẹ
"check" ở đúng 0.60 m, cùng số tia ngang; chỉ nhận đám điểm 3D khi hàng tia nằm ngang của nó khớp lần quét
check mới (>= CHECK_AGREE số tia lệch <= CHECK_TOL).
Bản thân check/scan cũng còn là dữ liệu vị trí CŨ một lúc sau khi dịch (đo ở bản đồ 2, 2026-10-21: tới +0,36 s mô
phỏng, dù dấu thời gian mới hơn) -> chỉ nhận check/scan có dấu thời gian sau lúc dịch + SETTLE_S. Bản đồ 1 được tạo
khi còn chờ 0,1 s; nếu check cũ thì đám điểm cũ "khớp" và bị ghép vào vị trí mới -> phải kiểm lại bản đồ 1.

Cần Gazebo chạy world KHÔNG có robot:
    ros2 launch ../robot_model/launch/hospital_sim.launch.py gui:=false rviz:=false robot:=false
    python3 scripts/auto_map3d.py
    python3 scripts/clean_map.py --raw maps/hospital_v2_raw.yaml --out maps/hospital.yaml
    python3 scripts/clean_map.py --raw maps/hospital_loc_raw.yaml --out maps/hospital_loc.yaml
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_map import L_FREE, L_OCC, grid_points, integrate_scan, stamp  # noqa: E402
from common import GridMap, rel, save_map  # noqa: E402

BAND = (0.03, 1.17)          # đáy thân robot 0.03 m; đỉnh 1.141 m + 3 cm
FLOOR_Z = 0.02
H3D, PLANE_Z = 0.60, 0.355
RANGE_3D = 10.0
MIN_HITS = 2
CHECK_TOL, CHECK_AGREE = 0.05, 0.9
SETTLE_S = 1.0               # s mô phỏng chờ sau khi dịch cảm biến (dữ liệu cũ kéo dài tới ~0,36 s)
INSIDE_R, INSIDE_FRAC = 0.15, 0.05
NAME = 'map_sensor'

def sensor_sdf(h_samples=720, v_samples=101, rate_3d=4):
    """SDF cảm biến bản đồ; mặc định 720 x 101 tia, 4 Hz (bản đồ 1). Ô check có cùng số tia ngang.
    rate_3d chỉ đổi NHỊP tính đám điểm (mỗi điểm lưới chỉ dùng một đám mới), không đổi hình học tia."""
    h_max = np.floor((np.pi - 2 * np.pi / h_samples) * 1e5) / 1e5   # 720 tia -> 3.13286 như bản đồ 1
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{NAME}">
    <static>true</static>
    <link name="link">
      <sensor name="band3d" type="ray">
        <pose>0 0 {H3D} 0 0 0</pose>
        <always_on>true</always_on>
        <update_rate>{rate_3d}</update_rate>
        <ray>
          <scan>
            <horizontal><samples>{h_samples}</samples><resolution>1</resolution>
              <min_angle>-3.14159</min_angle><max_angle>{h_max}</max_angle></horizontal>
            <vertical><samples>{v_samples}</samples><resolution>1</resolution>
              <min_angle>-0.87266</min_angle><max_angle>0.87266</max_angle></vertical>
          </scan>
          <range><min>0.05</min><max>{RANGE_3D}</max><resolution>0.001</resolution></range>
        </ray>
        <plugin name="band3d" filename="libgazebo_ros_ray_sensor.so">
          <ros><namespace>/{NAME}</namespace><remapping>~/out:=points</remapping></ros>
          <output_type>sensor_msgs/PointCloud2</output_type>
          <frame_name>{NAME}_3d</frame_name>
        </plugin>
      </sensor>
      <sensor name="check" type="ray">
        <pose>0 0 {H3D} 0 0 0</pose>
        <always_on>true</always_on>
        <update_rate>10</update_rate>
        <ray>
          <scan><horizontal><samples>{h_samples}</samples><resolution>1</resolution>
            <min_angle>-3.14159</min_angle><max_angle>{h_max}</max_angle></horizontal></scan>
          <range><min>0.05</min><max>{RANGE_3D}</max><resolution>0.001</resolution></range>
        </ray>
        <plugin name="check" filename="libgazebo_ros_ray_sensor.so">
          <ros><namespace>/{NAME}</namespace><remapping>~/out:=check</remapping></ros>
          <output_type>sensor_msgs/LaserScan</output_type>
          <frame_name>{NAME}_3d</frame_name>
        </plugin>
      </sensor>
      <sensor name="plane" type="ray">
        <pose>0 0 {PLANE_Z} 0 0 0</pose>
        <always_on>true</always_on>
        <update_rate>4</update_rate>
        <ray>
          <scan><horizontal><samples>1440</samples><resolution>1</resolution>
            <min_angle>-3.14159</min_angle><max_angle>3.13723</max_angle></horizontal></scan>
          <range><min>0.10</min><max>12.0</max><resolution>0.001</resolution></range>
        </ray>
        <plugin name="plane" filename="libgazebo_ros_ray_sensor.so">
          <ros><namespace>/{NAME}</namespace><remapping>~/out:=scan</remapping></ros>
          <output_type>sensor_msgs/LaserScan</output_type>
          <frame_name>{NAME}_plane</frame_name>
        </plugin>
      </sensor>
    </link>
  </model>
</sdf>
"""


def gz_model(*args):
    subprocess.run(['gz', 'model', '-m', NAME, *args], check=True, capture_output=True)


class Mapper3D:
    def __init__(self, g, h_samples=720):
        rclpy.init()
        self.h_samples = h_samples
        self.node = rclpy.create_node('auto_map3d', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.cloud = self.scan = self.check = None
        self.n_cloud = 0
        self.node.create_subscription(LaserScan, f'/{NAME}/check',
                                      lambda m: setattr(self, 'check', m), qos_profile_sensor_data)
        self.node.create_subscription(PointCloud2, f'/{NAME}/points', self.on_cloud, qos_profile_sensor_data)
        self.node.create_subscription(LaserScan, f'/{NAME}/scan',
                                      lambda m: setattr(self, 'scan', m), qos_profile_sensor_data)
        self.g = g
        shape = (g.h, g.w)
        self.band = np.zeros(shape, np.int32)
        self.floor = np.zeros(shape, np.int32)
        self.loc_hits = np.zeros(shape, np.int32)
        self.loc_miss = np.zeros(shape, np.int32)
        self.zmin = np.full(shape, np.inf)                    # độ cao thấp nhất của điểm chạm trong dải (chẩn đoán)
        self.t_capture = self.t_integrate = 0.0
        self.why = None                                       # lý do bỏ điểm gần nhất (chẩn đoán)

    def on_cloud(self, m):
        self.cloud = m
        self.n_cloud += 1

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def spin_until(self, cond, timeout):
        t0 = time.monotonic()
        while not cond():
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.monotonic() - t0 > timeout:
                return False
        return True

    def capture(self, x, y):
        """Dịch chuyển, chờ check và scan mới, rồi chờ đám điểm 3D có hàng ngang khớp check."""
        gz_model('-x', f'{x:.3f}', '-y', f'{y:.3f}', '-z', '0', '-R', '0', '-P', '0', '-Y', '0')
        t_req = self.now() + SETTLE_S
        self.scan = self.check = None
        if not self.spin_until(lambda: self.scan is not None and self.check is not None
                               and stamp(self.scan) > t_req and stamp(self.check) > t_req, 20):
            self.why = 'không có scan/check mới'
            return None
        check = np.asarray(self.check.ranges, dtype=np.float64)
        seen = self.n_cloud
        t0 = time.monotonic()
        while time.monotonic() - t0 < 40:
            if not self.spin_until(lambda: self.n_cloud > seen, 40 - (time.monotonic() - t0)):
                break
            seen = self.n_cloud
            if self.agrees(self.cloud, check):
                return self.cloud, self.scan
        self.why = 'đám điểm 3D không khớp check'
        return None

    def agrees(self, cloud, check):
        """Hàng tia nằm ngang của đám điểm 3D có khớp lần quét check (cùng gốc, cùng hướng tia) không."""
        p = read_points_numpy(cloud, field_names=('x', 'y', 'z'), skip_nans=True).astype(np.float64)
        rh = np.hypot(p[:, 0], p[:, 1])
        row = np.abs(np.arctan2(p[:, 2], rh)) < np.radians(0.25)
        az = np.arctan2(p[row, 1], p[row, 0])
        n = self.h_samples
        k = np.round((az + np.pi) / (2 * np.pi / n)).astype(int) % n
        r3 = np.minimum(np.linalg.norm(p[row], axis=1), RANGE_3D)
        rc = np.minimum(np.where(np.isfinite(check), check, RANGE_3D), RANGE_3D)[k]
        return len(r3) >= 300 * n / 720 and np.mean(np.abs(r3 - rc) <= CHECK_TOL) >= CHECK_AGREE

    def cells(self, wx, wy):
        g = self.g
        cc = np.floor((wx - g.ox) / g.res).astype(int)
        rr = g.h - 1 - np.floor((wy - g.oy) / g.res).astype(int)
        ok = (rr >= 0) & (rr < g.h) & (cc >= 0) & (cc < g.w)
        return rr[ok] * g.w + cc[ok]

    def cells_z(self, wx, wy, wz):
        g = self.g
        cc = np.floor((wx - g.ox) / g.res).astype(int)
        rr = g.h - 1 - np.floor((wy - g.oy) / g.res).astype(int)
        ok = (rr >= 0) & (rr < g.h) & (cc >= 0) & (cc < g.w)
        return wz[ok]

    def integrate(self, cloud, scan, x, y):
        p = read_points_numpy(cloud, field_names=('x', 'y', 'z'), skip_nans=True).astype(np.float64)
        r = np.linalg.norm(p, axis=1)
        if np.mean(r < INSIDE_R) > INSIDE_FRAC:
            self.why = 'cảm biến nằm trong đồ vật'
            return False
        p = p[np.isfinite(r) & (r < RANGE_3D - 0.01)]
        wx, wy, wz = x + p[:, 0], y + p[:, 1], H3D + p[:, 2]
        inb = (wz >= BAND[0]) & (wz <= BAND[1])
        idx = self.cells(wx[inb], wy[inb])
        np.add.at(self.band.ravel(), idx, 1)
        np.minimum.at(self.zmin.ravel(), idx, self.cells_z(wx[inb], wy[inb], wz[inb]))
        fl = wz < FLOOR_Z
        np.add.at(self.floor.ravel(), np.unique(self.cells(wx[fl], wy[fl])), 1)
        integrate_scan(self.g, self.loc_hits, self.loc_miss, scan, x, y, 0.0)
        return True

    def planning(self):
        return planning_map(self.band, self.floor, self.loc_miss)

    def localization(self):
        return localization_map(self.loc_hits, self.loc_miss)


def planning_map(band, floor, loc_miss):
    """Vật cản nếu >= MIN_HITS tia 3D chạm trong dải; trống nếu có bằng chứng trống và không là vật cản."""
    occ = band >= MIN_HITS
    return ((floor > 0) | (loc_miss > 0)) & ~occ, occ


def localization_map(loc_hits, loc_miss):
    occ = loc_hits * L_OCC > loc_miss * L_FREE
    return (loc_miss > 0) & ~occ, occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed-map', default='maps/hospital_raw.yaml', help='như auto_map.py: đặt lưới điểm và khung lưới')
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--clearance', type=float, default=0.30)
    ap.add_argument('--limit', type=int, default=None, help='chỉ chạy N điểm đầu (thử)')
    ap.add_argument('--out', default='maps/hospital_v2_raw.yaml')
    ap.add_argument('--out-loc', default='maps/hospital_loc_raw.yaml')
    ap.add_argument('--h-samples', type=int, default=720, help='số tia ngang của LiDAR 3D và check (bản đồ 1: 720)')
    ap.add_argument('--v-samples', type=int, default=101, help='số tia đứng trên ±50° (bản đồ 1: 101)')
    ap.add_argument('--rate-3d', type=float, default=4,
                    help='nhịp LiDAR 3D (Hz); world nặng: 1 Hz đỡ tính các đám điểm bị bỏ (bản đồ 1, 2: 4 Hz)')
    ap.add_argument('--part', default=None, metavar='K/N',
                    help='chỉ quét điểm thứ K, K+N, K+2N... (chia cho N Gazebo chạy song song; gộp bằng merge_counts.py)')
    args = ap.parse_args()

    seed = GridMap(args.seed_map)
    pts = grid_points(seed, args.spacing, args.clearance)[:args.limit]
    if args.part:
        k, n = (int(v) for v in args.part.split('/'))
        pts = pts[k::n]
    m = Mapper3D(seed, args.h_samples)
    with tempfile.NamedTemporaryFile('w', suffix='.sdf', delete=False) as f:
        f.write(sensor_sdf(args.h_samples, args.v_samples, args.rate_3d))
    # dùng lại cảm biến nếu đã có (đang phát dữ liệu): xoá rồi tạo lại cùng tên làm plugin gazebo_ros để lại node cũ
    # không phát dữ liệu; `gz model -p` treo nếu mô hình chưa có nên không dùng để kiểm tra
    if not m.spin_until(lambda: m.cloud is not None, 5):
        gz_model('-f', f.name, '-x', f'{pts[0][0]:.3f}', '-y', f'{pts[0][1]:.3f}', '-z', '0')
    if not m.spin_until(lambda: m.cloud is not None and m.scan is not None and m.check is not None, 60):
        sys.exit('Không nhận được dữ liệu cảm biến bản đồ: Gazebo đã chạy chưa?')
    if len(m.check.ranges) != args.h_samples:
        sys.exit(f'Cảm biến đang có {len(m.check.ranges)} tia ngang, khác --h-samples {args.h_samples}: khởi động lại Gazebo')
    print(f'{len(pts)} điểm lưới, bước {args.spacing} m')
    used, skipped, why, t0 = 0, [], [], time.monotonic()
    for i, (x, y) in enumerate(pts):
        t = time.monotonic()
        got = m.capture(x, y)
        m.t_capture += time.monotonic() - t
        t = time.monotonic()
        if got is not None and m.integrate(*got, x, y):
            m.t_integrate += time.monotonic() - t
            used += 1
        else:
            skipped.append((x, y))
            why.append(m.why)
        if (i + 1) % 50 == 0:
            el = time.monotonic() - t0
            print(f'  {i + 1}/{len(pts)}  dùng {used}, bỏ {len(skipped)}, còn ~{el / (i + 1) * (len(pts) - i - 1) / 60:.0f} phút',
                  flush=True)
    free, occ = m.planning()
    out = save_map(free, occ, seed.meta, args.out)
    lfree, locc = m.localization()
    out_loc = save_map(lfree, locc, seed.meta, args.out_loc)
    np.savez_compressed(rel(args.out).with_suffix('.counts.npz'), band=m.band, floor=m.floor,
                        loc_hits=m.loc_hits, loc_miss=m.loc_miss, zmin=m.zmin, points=np.array(pts),
                        skipped=np.array(skipped).reshape(-1, 2), skipped_why=np.array(why, dtype=str),
                        h_samples=args.h_samples, v_samples=args.v_samples, rate_3d=args.rate_3d)
    a = seed.res ** 2
    print(f'Xong: dùng {used}/{len(pts)} điểm; thời gian chờ cảm biến {m.t_capture:.0f} s, xử lý {m.t_integrate:.0f} s')
    for w in sorted(set(why)):
        print(f'  bỏ vì {w}: {why.count(w)}')
    print(f'  lập kế hoạch -> {out}: trống {free.sum() * a:.1f} m², vật cản {int(occ.sum())} ô')
    print(f'  định vị (0.355 m) -> {out_loc}: trống {lfree.sum() * a:.1f} m², vật cản {int(locc.sum())} ô')


if __name__ == '__main__':
    main()
