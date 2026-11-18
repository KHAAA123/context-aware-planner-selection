#!/usr/bin/env python3
"""B6 (step_b/PREREG_B6.md): như run_step_b.py nhưng điều hướng bằng cây hành vi MẶC ĐỊNH của Nav2 Humble
(navigate_to_pose_w_replanning_and_recovery: vạch lại 1 Hz bằng cùng planner, phục hồi xoá costmap / quay / chờ / lùi,
tối đa 6 lần), thay cho "lập đường một lần rồi bám".

Mỗi lượt (giống run_step_b.py ở mọi chỗ khác):
  1. đặt robot ở điểm đi, AMCL nhận pose (Runner.place);
  2. ComputePathToPose(planner) một lần: đường BAN ĐẦU, lưu vào npz `path` (đặc trưng đường cho bộ chọn tính từ đường này,
     giống hệt giao thức một lần vì planner tất định);
  3. NavigateToPose(goal, behavior_tree = step_b/config/bt_b6/<planner>.xml); ghi /ground_truth, /imu, /cmd_vel tới khi
     xong hoặc hết thời gian (CÙNG công thức: max(60 s, 3 L / 0,5 + 20 s), L = độ dài đường ban đầu);
  4. huỷ sớm (< 8 s hoặc < 0,5 m) -> đặt lại và thử lại 1 lần (như run_step_b.py).
status_note ghi số lần phục hồi của Nav2 (feedback number_of_recoveries) dạng `rec:N`.
    python3 step_b/scripts/run_step_b6.py --pairs P.csv --results DIR --planners AStar ThetaStar FM2 Voronoi FM2_s300
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient

from run_step_b import FIELDS, Runner, quat, read_pairs

BT_DIR = Path(__file__).resolve().parents[1] / 'config' / 'bt_b6'


class RunnerB6(Runner):
    def __init__(self):
        super().__init__(people=False)
        self.nav_ac = ActionClient(self.node, NavigateToPose, 'navigate_to_pose')
        self.n_rec = 0

    def navigate(self, pair, planner, timeout):
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = self.node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = pair['gx'], pair['gy']
        q = quat(pair['gyaw'])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        g.pose = ps
        g.behavior_tree = str(BT_DIR / f'{planner}.xml')
        self.n_rec = 0

        def on_fb(m):
            self.n_rec = max(self.n_rec, int(m.feedback.number_of_recoveries))

        self.rec = {'gt': [], 'imu': [], 'cmd': [], 'people': []}
        t0 = self.now()
        h = self.wait_future(self.nav_ac.send_goal_async(g, feedback_callback=on_fb), 10)
        if h is None or not h.accepted:
            self.rec = None
            return 'rejected', 0.0, {}
        fut = h.get_result_async()
        done = self.spin_for(timeout, lambda: fut.done(), wall_timeout=timeout * 4 + 60)
        t1 = self.now()
        if not done:
            self.wait_future(h.cancel_goal_async(), 5)
            self.spin_for(1.0, lambda: fut.done())
            status = 'timeout'
        else:
            st = fut.result().status
            status = {GoalStatus.STATUS_SUCCEEDED: 'succeeded', GoalStatus.STATUS_ABORTED: 'aborted',
                      GoalStatus.STATUS_CANCELED: 'canceled'}.get(st, f'status_{st}')
        self.stop()
        rec, self.rec = self.rec, None
        return status, t1 - t0, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--planners', nargs='*', default=['AStar', 'ThetaStar', 'FM2', 'Voronoi'])
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    for p in args.planners:
        assert (BT_DIR / f'{p}.xml').exists(), f'thiếu cây hành vi cho {p}'
    res = Path(args.results)
    (res / 'runs').mkdir(parents=True, exist_ok=True)
    out = res / 'runs.csv'
    done = set()
    if out.exists():
        with open(out, newline='', encoding='utf-8') as f:
            done = {(int(r['pair_id']), r['planner']) for r in csv.DictReader(f)}
    pairs = read_pairs(args.pairs)[:args.limit]
    run = RunnerB6()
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
    if not (run.plan_ac.wait_for_server(timeout_sec=180) and run.nav_ac.wait_for_server(timeout_sec=180)):
        raise SystemExit('Không thấy action compute_path_to_pose / navigate_to_pose: đã chạy step_b6.launch.py chưa?')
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
                    status, t_nav, rec = run.navigate(pair, planner, timeout)
                    gt = np.array(rec.get('gt', []))
                    moved = float(np.hypot(*(gt[-1, 1:3] - gt[0, 1:3]))) if len(gt) > 1 else 0.0
                    note = []
                    if status == 'aborted' and (t_nav < 8.0 or moved < 0.5):
                        err = run.place(pair['sx'], pair['sy'], pair['syaw'])
                        status, t_nav, rec = run.navigate(pair, planner, timeout)
                        note.append('retry')
                    note.append(f'rec:{run.n_rec}')
                    p = run.gt.pose.pose.position
                    fname = res / 'runs' / planner / f'{pair["pair_id"]:04d}.npz'
                    fname.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fname, path=pts, gt=np.array(rec.get('gt', [])),
                                        imu=np.array(rec.get('imu', [])), cmd=np.array(rec.get('cmd', [])),
                                        people=np.zeros((0, 4)), goal=np.array([pair['gx'], pair['gy']]))
                    row.update({'plan_len_m': round(plen, 3), 'status': status, 'nav_time_s': round(t_nav, 2),
                                'final_dist_m': round(math.hypot(p.x - pair['gx'], p.y - pair['gy']), 3),
                                'status_note': ' '.join(note), 'log_file': str(fname)})
                w.writerow(row)
                f.flush()
                print(f'cặp {pair["pair_id"]:3d} {planner:9s} {row["status"]:9s} t={row["nav_time_s"]} s '
                      f'L_plan={row["plan_len_m"]} m  cách đích {row["final_dist_m"]} m {row["status_note"]}', flush=True)


if __name__ == '__main__':
    main()
