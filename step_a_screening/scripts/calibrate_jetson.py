#!/usr/bin/env python3
"""Việc 9: hệ số thời gian k = t_Jetson / t_laptop, đo bằng NavFn (A*) trên cùng bản đồ và cặp điểm.

Trên Jetson (ROS 2 Foxy), sau khi chạy launch với config/nav2_jetson_foxy.yaml:
    python3 scripts/calibrate_jetson.py --mode jetson --n 20
  Foxy không có trường use_start, nên vị trí xuất phát được đặt bằng TF odom->base_link
  (TẮT node tf_odom_base của launch trước khi chạy, script tự phát TF này).
Trên laptop, sau khi run_planners.py đã chạy cấu hình H:
    python3 scripts/calibrate_jetson.py --mode factor
  -> in ra k; ghi giá trị này vào timing.jetson_factor_k trong frozen_params.yaml.
CHƯA THỬ trên Foxy.
"""
import argparse
import csv
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_pairs, rel  # noqa: E402


def run_jetson(args):
    import rclpy
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from tf2_ros import StaticTransformBroadcaster

    rclpy.init()
    node = Node('jetson_calibration')
    tfb = StaticTransformBroadcaster(node)
    ac = ActionClient(node, ComputePathToPose, 'compute_path_to_pose')
    if not ac.wait_for_server(timeout_sec=30.0):
        sys.exit('Không thấy action compute_path_to_pose.')
    pairs = read_pairs(Path(args.results) / 'pairs_H.csv')[:args.n]
    out = rel(Path(args.results) / 'jetson_navfn.csv')
    rows = []
    for p in pairs:
        tf = TransformStamped()
        tf.header.stamp = node.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = 'odom', 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = p['sx'], p['sy']
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(p['syaw'] / 2), math.cos(p['syaw'] / 2)
        tfb.sendTransform(tf)
        end = time.time() + 1.0
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        goal = ComputePathToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x, pose.pose.position.y = p['gx'], p['gy']
        pose.pose.orientation.w = 1.0
        setattr(goal, 'goal' if hasattr(goal, 'goal') else 'pose', pose)
        goal.planner_id = args.planner_id
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            send = ac.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, send, timeout_sec=30.0)
            handle = send.result()
            if handle is None or not handle.accepted:
                break
            rf = handle.get_result_async()
            rclpy.spin_until_future_complete(node, rf, timeout_sec=30.0)
            res = rf.result()
            if res is None or res.status != GoalStatus.STATUS_SUCCEEDED:
                break
            times.append((time.perf_counter() - t0) * 1e3)
        rows.append({'pair_id': p['pair_id'], 't_client_ms': round(statistics.median(times), 3) if times else ''})
        print(p['pair_id'], rows[-1]['t_client_ms'])
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['pair_id', 't_client_ms'])
        w.writeheader()
        w.writerows(rows)
    print('->', out)
    rclpy.shutdown()


def run_factor(args):
    with open(rel(Path(args.results) / 'jetson_navfn.csv'), newline='', encoding='utf-8') as f:
        jet = {int(r['pair_id']): float(r['t_client_ms']) for r in csv.DictReader(f) if r['t_client_ms']}
    with open(rel(Path(args.results) / 'raw.csv'), newline='', encoding='utf-8') as f:
        lap = {int(r['pair_id']): float(r['t_client_ms']) for r in csv.DictReader(f)
               if r['config'] == 'H' and r['planner'] == 'AStar' and r['found'] == '1' and r['t_client_ms']}
    ratios = [jet[k] / lap[k] for k in jet if k in lap and lap[k] > 0]
    if not ratios:
        sys.exit('Không có cặp chung giữa jetson_navfn.csv và raw.csv (H, AStar).')
    k = statistics.median(ratios)
    print(f'{len(ratios)} cặp; k = {k:.2f} (min {min(ratios):.2f}, max {max(ratios):.2f})')
    print('Ghi giá trị này vào timing.jetson_factor_k trong config/frozen_params.yaml')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['jetson', 'factor'], required=True)
    ap.add_argument('--results', default='results')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--planner-id', default='AStar')
    args = ap.parse_args()
    run_jetson(args) if args.mode == 'jetson' else run_factor(args)


if __name__ == '__main__':
    main()
