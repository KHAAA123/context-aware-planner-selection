#!/usr/bin/env python3
"""Bước B: chạy kín vòng từng (cặp, planner) trong Gazebo, giao thức "lập đường một lần rồi bám".

Mỗi lượt:
  1. dừng robot, dịch robot tới điểm đi (gz model), chờ ổn định; gửi /initialpose cho AMCL bằng pose thật;
  2. ComputePathToPose(planner_id, use_start = pose thật) -> đường;
  3. FollowPath(đường) với Regulated Pure Pursuit; ghi /ground_truth (50 Hz), /imu (100 Hz), /cmd_vel cho tới khi
     xong hoặc quá thời gian (max(60 s, 3 x L / 0.5 m/s + 20 s), thời gian mô phỏng);
  4. lưu runs/<planner>/<pair>.npz và một dòng runs.csv. Chạy tiếp được nếu bị ngắt.

Cần: ros2 launch step_b/launch/step_b.launch.py (đã source nav2_ws/install/setup.bash).
    python3 step_b/scripts/run_step_b.py --pairs step_b/results_pilot/pairs_H.csv --results step_b/results_pilot
    ... --planners 'Sel:1,0,0' 'Sel:0,0,1'     # chạy thật bộ chọn ở bối cảnh khẩn cấp / đông người
"""
import argparse
import csv
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import ComputePathToPose, FollowPath
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray

FIELDS = ['pair_id', 'planner', 'plan_ok', 'plan_ms', 'plan_len_m', 'status', 'nav_time_s', 'final_dist_m',
          'start_err_m', 'status_note', 'log_file']
ROBOT = 'hospital_robot'


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_s(st):
    return st.sec + st.nanosec * 1e-9


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class Runner:
    def __init__(self, people=False):
        rclpy.init()
        self.node = rclpy.create_node('step_b_runner', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        n = self.node
        self.plan_ac = ActionClient(n, ComputePathToPose, 'compute_path_to_pose')
        self.select_ac = ActionClient(n, ComputePathToPose, 'select_path')    # path_selector_node.py
        self.ctx_pub = n.create_publisher(Float32MultiArray, '/selector/context', 10)
        self.follow_ac = ActionClient(n, FollowPath, 'follow_path')
        self.init_pub = n.create_publisher(PoseWithCovarianceStamped, 'initialpose', 10)
        self.clear_local = n.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap')
        self.cmd_pub = n.create_publisher(Twist, 'cmd_vel', 10)
        self.gt = None
        self.amcl = None
        self.rec = None   # danh sách ghi khi đang chạy
        n.create_subscription(Odometry, 'ground_truth', self.on_gt, 50)
        n.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
        n.create_subscription(Twist, 'cmd_vel', self.on_cmd, 50)
        n.create_subscription(PoseWithCovarianceStamped, 'amcl_pose', lambda m: setattr(self, 'amcl', m), 10)
        if people:                     # Bước C: vị trí người đi bộ HuNavSim (people_msgs, khung map)
            from people_msgs.msg import People
            n.create_subscription(People, 'people', self.on_people, 10)

    def on_people(self, m):
        if self.rec is not None:
            t = stamp_s(m.header.stamp)
            for k, ps in enumerate(m.people):
                pid = int(ps.name) if ps.name.isdigit() else k
                self.rec['people'].append((t, pid, ps.position.x, ps.position.y))

    # ---------- thời gian, chờ ----------
    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, sim_s, cond=None, wall_timeout=None):
        t0, w0 = self.now(), time.monotonic()
        wall_timeout = wall_timeout or sim_s * 10 + 30
        while self.now() - t0 < sim_s:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if cond is not None and cond():
                return True
            if time.monotonic() - w0 > wall_timeout:
                return False
        return cond is None

    def wait_future(self, fut, sim_timeout):
        self.spin_for(sim_timeout, lambda: fut.done())
        return fut.result() if fut.done() else None

    # ---------- ghi dữ liệu ----------
    def on_gt(self, m):
        self.gt = m
        if self.rec is not None:
            p, t = m.pose.pose, m.twist.twist
            self.rec['gt'].append((stamp_s(m.header.stamp), p.position.x, p.position.y, yaw_of(p.orientation),
                                   t.linear.x, t.linear.y, t.angular.z))

    def on_imu(self, m):
        if self.rec is not None:
            a, w = m.linear_acceleration, m.angular_velocity
            self.rec['imu'].append((stamp_s(m.header.stamp), a.x, a.y, a.z, w.z))

    def on_cmd(self, m):
        if self.rec is not None:
            self.rec['cmd'].append((self.now(), m.linear.x, m.angular.z))

    # ---------- đặt robot ----------
    def stop(self):
        for _ in range(3):
            self.cmd_pub.publish(Twist())
            self.spin_for(0.05)

    def place(self, x, y, yaw):
        self.stop()
        subprocess.run(['gz', 'model', '-m', ROBOT, '-x', f'{x:.3f}', '-y', f'{y:.3f}', '-z', '0.02',
                        '-R', '0', '-P', '0', '-Y', f'{yaw:.4f}'], check=True, capture_output=True,
                       timeout=30)   # gzserver không trả lời công cụ gz -> lỗi -> run_map.sh khởi động lại ngăn
        self.spin_for(1.0)
        self.stop()
        self.spin_for(0.5)
        p = self.gt.pose.pose
        err = math.hypot(p.position.x - x, p.position.y - y)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.pose = p
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02 ** 2
        cov[35] = 0.02 ** 2
        msg.pose.covariance = cov
        # chờ AMCL nhận pose mới: bản tin amcl_pose đầu tiên có thể vẫn là pose CŨ (đích của lượt trước), khi đó
        # controller tưởng robot đã tới đích hoặc không tìm thấy robot trên đường
        def converged():
            if self.amcl is None:
                return False
            a = self.amcl.pose.pose
            dyaw = (yaw_of(a.orientation) - yaw_of(p.orientation) + math.pi) % (2 * math.pi) - math.pi
            return math.hypot(a.position.x - p.position.x, a.position.y - p.position.y) < 0.10 and abs(dyaw) < 0.1
        self.amcl = None
        for _ in range(5):
            self.init_pub.publish(msg)
            if self.spin_for(1.5, converged):
                break
        else:
            raise RuntimeError(f'AMCL không nhận pose ban đầu tại ({x:.2f}, {y:.2f})')
        # AMCL phát map->odom với dấu thời gian sớm hơn transform_tolerance (0.5 s): trong khoảng đó tf2 còn nội suy
        # từ biến đổi CŨ và controller thấy robot ở chỗ khác ("Resulting plan has 0 poses") -> chờ hết khoảng này
        self.spin_for(1.5)
        # costmap cục bộ ở khung odom; odometry encoder không nhảy khi dịch robot nên vật cản đã đánh dấu ở lượt trước
        # bị "dán" lên chỗ mới (LiDAR chỉ xoá trong cung 222°) -> controller báo va chạm giả. Xoá sạch rồi chờ quét mới.
        if self.clear_local.wait_for_service(timeout_sec=5.0):
            self.wait_future(self.clear_local.call_async(ClearEntireCostmap.Request()), 5)
        self.spin_for(1.0)
        return err

    # ---------- một lượt ----------
    def plan(self, pair, planner, from_current=False):
        """planner = tên plugin, hoặc 'Sel:u,f,rho' để gọi bộ chọn theo bối cảnh (path_selector_node.py).
        from_current: vạch lại từ vị trí hiện tại của robot (Bước C, khi bị chặn)."""
        client = self.plan_ac
        g = ComputePathToPose.Goal()
        g.planner_id = planner
        if planner.startswith('Sel:'):
            ctx = [float(v) for v in planner[4:].split(',')]
            for _ in range(3):
                self.ctx_pub.publish(Float32MultiArray(data=ctx))
                self.spin_for(0.1)
            client, g.planner_id = self.select_ac, ''
        g.use_start = not from_current
        for attr, (x, y, yaw) in (('start', (pair['sx'], pair['sy'], pair['syaw'])),
                                  ('goal', (pair['gx'], pair['gy'], pair['gyaw']))):
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.header.stamp = self.node.get_clock().now().to_msg()
            ps.pose.position.x, ps.pose.position.y = x, y
            q = quat(yaw)
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
            setattr(g, attr, ps)
        h = self.wait_future(client.send_goal_async(g), 10)
        if h is None or not h.accepted:
            return None, math.nan
        r = self.wait_future(h.get_result_async(), 60)
        if r is None or r.status != GoalStatus.STATUS_SUCCEEDED or len(r.result.path.poses) < 2:
            return None, math.nan
        pt = r.result.planning_time
        return r.result.path, pt.sec * 1e3 + pt.nanosec / 1e6

    def follow(self, path, timeout):
        g = FollowPath.Goal()
        g.path = path
        g.controller_id = 'FollowPath'
        g.goal_checker_id = 'goal_checker'
        self.rec = {'gt': [], 'imu': [], 'cmd': [], 'people': []}
        t0 = self.now()
        h = self.wait_future(self.follow_ac.send_goal_async(g), 10)
        if h is None or not h.accepted:
            self.rec = None
            return 'rejected', 0.0, {}
        fut = h.get_result_async()
        done = self.spin_for(timeout, lambda: fut.done(), wall_timeout=timeout * 4 + 60)
        t1 = self.now()
        if not done:
            cf = h.cancel_goal_async()
            self.wait_future(cf, 5)
            status = 'timeout'
        else:
            st = fut.result().status
            status = {GoalStatus.STATUS_SUCCEEDED: 'succeeded', GoalStatus.STATUS_ABORTED: 'aborted',
                      GoalStatus.STATUS_CANCELED: 'canceled'}.get(st, f'status_{st}')
        self.stop()
        rec, self.rec = self.rec, None
        return status, t1 - t0, rec


def read_pairs(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['pair_id'] = int(r['pair_id'])
        for k in ('sx', 'sy', 'syaw', 'gx', 'gy', 'gyaw'):
            r[k] = float(r[k])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--planners', nargs='*', default=['AStar', 'ThetaStar', 'FM2', 'Voronoi'])
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--people', action='store_true', help='Bước C: ghi vị trí người đi bộ (topic people)')
    ap.add_argument('--replan', type=int, default=0,
                    help='Bước C: số lần vạch lại tối đa (cùng planner, từ vị trí hiện tại) khi bị huỷ giữa đường')
    args = ap.parse_args()
    res = Path(args.results)
    (res / 'runs').mkdir(parents=True, exist_ok=True)
    out = res / 'runs.csv'
    done = set()
    if out.exists():
        with open(out, newline='', encoding='utf-8') as f:
            done = {(int(r['pair_id']), r['planner']) for r in csv.DictReader(f)}
    pairs = read_pairs(args.pairs)[:args.limit]
    run = Runner(people=args.people)
    # Nav2 chỉ kích hoạt xong khi AMCL có pose (map->odom): gửi pose thật hiện tại làm pose ban đầu
    run.spin_for(30.0, lambda: run.gt is not None, wall_timeout=60)
    if run.gt is not None:
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.pose.pose = run.gt.pose.pose
        m.pose.covariance[0] = m.pose.covariance[7] = m.pose.covariance[35] = 0.02 ** 2
        for _ in range(3):
            m.header.stamp = run.node.get_clock().now().to_msg()
            run.init_pub.publish(m)
            run.spin_for(1.0)
    if not (run.plan_ac.wait_for_server(timeout_sec=180) and run.follow_ac.wait_for_server(timeout_sec=180)):
        raise SystemExit('Không thấy action compute_path_to_pose / follow_path: đã chạy step_b.launch.py chưa?')
    new = not out.exists()
    with open(out, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for pair in pairs:
            for planner in args.planners:
                if (pair['pair_id'], planner) in done:
                    continue
                err = run.place(pair['sx'], pair['sy'], pair['syaw'])
                path, plan_ms = run.plan(pair, planner)
                row = {'pair_id': pair['pair_id'], 'planner': planner, 'plan_ok': int(path is not None),
                       'plan_ms': round(plan_ms, 2), 'start_err_m': round(err, 3), 'status': 'no_plan',
                       'nav_time_s': '', 'final_dist_m': '', 'plan_len_m': '', 'status_note': '', 'log_file': ''}
                if path is not None:
                    pts = np.array([[p.pose.position.x, p.pose.position.y] for p in path.poses])
                    plen = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                    timeout = max(60.0, 3 * plen / 0.5 + 20)
                    status, t_nav, rec = run.follow(path, timeout)
                    gt = np.array(rec.get('gt', []))
                    moved = float(np.hypot(*(gt[-1, 1:3] - gt[0, 1:3]))) if len(gt) > 1 else 0.0
                    if status == 'aborted' and (t_nav < 8.0 or moved < 0.5):   # huỷ sớm (TF/AMCL chưa ổn): thử lại 1 lần
                        err = run.place(pair['sx'], pair['sy'], pair['syaw'])
                        status, t_nav, rec = run.follow(path, timeout)
                        row['status_note'] = 'retry'
                    n_replan = 0
                    while status == 'aborted' and n_replan < args.replan:    # Bước C: bị chặn -> vạch lại
                        path2, _ = run.plan(pair, planner, from_current=True)
                        if path2 is None:
                            break
                        n_replan += 1
                        status, t2, rec2 = run.follow(path2, timeout)
                        t_nav += t2
                        for k, v in rec2.items():
                            rec.setdefault(k, []).extend(v)
                    if n_replan:
                        row['status_note'] = (row['status_note'] + ' ' if row['status_note'] else '') + f'replan:{n_replan}'
                    p = run.gt.pose.pose.position
                    fname = res / 'runs' / planner / f'{pair["pair_id"]:04d}.npz'
                    fname.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fname, path=pts, gt=np.array(rec.get('gt', [])),
                                        imu=np.array(rec.get('imu', [])), cmd=np.array(rec.get('cmd', [])),
                                        people=np.array(rec.get('people', [])).reshape(-1, 4),
                                        goal=np.array([pair['gx'], pair['gy']]))
                    row.update({'plan_len_m': round(plen, 3), 'status': status, 'nav_time_s': round(t_nav, 2),
                                'final_dist_m': round(math.hypot(p.x - pair['gx'], p.y - pair['gy']), 3),
                                'log_file': str(fname)})
                w.writerow(row)
                f.flush()
                print(f'cặp {pair["pair_id"]:3d} {planner:9s} {row["status"]:9s} t={row["nav_time_s"]} s '
                      f'L_plan={row["plan_len_m"]} m  cách đích {row["final_dist_m"]} m', flush=True)


if __name__ == '__main__':
    main()
