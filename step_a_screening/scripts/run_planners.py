#!/usr/bin/env python3
"""Việc 7: gọi lần lượt từng planner Nav2 cho mọi cặp điểm, ghi kết quả vào results/raw.csv.

Cần chạy trước (terminal khác, trong container Humble):
    ros2 launch launch/step_a.launch.py map:=$PWD/maps/hospital.yaml
Sau đó:
    python3 scripts/run_planners.py [--scenarios ...] [--configs A0 B] [--planners AStar ThetaStar]
Script tự đổi bản đồ cho từng cấu hình qua service /map_server/load_map và chạy tiếp được nếu bị ngắt.
Các planner được gọi tuần tự, không song song, để đo thời gian công bằng.
"""
import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from nav2_msgs.srv import LoadMap
from rclpy.action import ActionClient
from rclpy.node import Node

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import append_raw, done_keys, params, path_file, read_pairs, rel, scenarios  # noqa: E402


class Runner(Node):
    def __init__(self):
        super().__init__('step_a_runner')
        self.action = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.load = self.create_client(LoadMap, '/map_server/load_map')

    def wait_ready(self):
        if not self.action.wait_for_server(timeout_sec=30.0):
            sys.exit('Không thấy action compute_path_to_pose. Đã chạy launch/step_a.launch.py chưa?')
        if not self.load.wait_for_service(timeout_sec=30.0):
            sys.exit('Không thấy service /map_server/load_map.')

    def load_map(self, yaml_path, settle_s):
        req = LoadMap.Request()
        req.map_url = str(rel(yaml_path))
        fut = self.load.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=30.0)
        res = fut.result()
        if res is None or res.result != LoadMap.Response.RESULT_SUCCESS:
            sys.exit(f'Không nạp được bản đồ {yaml_path}')
        end = time.time() + settle_s          # chờ global costmap nhận bản đồ mới
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    def pose(self, x, y, yaw):
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def plan(self, pair, planner_id, timeout):
        goal = ComputePathToPose.Goal()
        goal.start = self.pose(pair['sx'], pair['sy'], pair['syaw'])
        goal.goal = self.pose(pair['gx'], pair['gy'], pair['gyaw'])
        goal.planner_id = planner_id
        goal.use_start = True
        t0 = time.perf_counter()
        send = self.action.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=timeout)
        handle = send.result()
        if handle is None or not handle.accepted:
            return False, None, math.nan, (time.perf_counter() - t0) * 1e3
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=timeout)
        t_client = (time.perf_counter() - t0) * 1e3
        res = res_fut.result()
        if res is None:
            handle.cancel_goal_async()
            return False, None, math.nan, t_client
        ok = res.status == GoalStatus.STATUS_SUCCEEDED and len(res.result.path.poses) > 1
        pt = getattr(res.result, 'planning_time', None)
        t_server = pt.sec * 1e3 + pt.nanosec / 1e6 if pt is not None else math.nan
        path = None
        if ok:
            path = np.array([[q.pose.position.x, q.pose.position.y] for q in res.result.path.poses])
        return ok, path, t_server, t_client


def fmt(v):
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) else round(v, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    ap.add_argument('--configs', nargs='*')
    ap.add_argument('--planners', nargs='*')
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    tm = prm['timing']
    planners = args.planners or (prm['planners']['nav2'] + prm['planners']['reference'])
    raw = Path(args.results) / 'raw.csv'
    done = done_keys(raw)

    rclpy.init()
    node = Runner()
    node.wait_ready()
    try:
        for name, cfg in scen['configs'].items():
            if args.configs and name not in args.configs:
                continue
            pairs = read_pairs(Path(args.results) / f'pairs_{cfg["pairs"]}.csv')
            node.get_logger().info(f'[{name}] nạp bản đồ {cfg["map"]}')
            node.load_map(cfg['map'], tm['map_settle_s'])
            for planner in planners:
                todo = [p for p in pairs if (name, p['pair_id'], planner) not in done]
                if not todo:
                    continue
                for p in pairs[:tm['warmup_calls']]:        # làm nóng, bỏ kết quả
                    node.plan(p, planner, tm['timeout_s'])
                n_found = 0
                for p in todo:
                    ok, path, t_srv, t_cli = node.plan(p, planner, tm['timeout_s'])
                    srv, cli = [t_srv], [t_cli]
                    for _ in range(tm['repeats'] - 1):
                        _, _, a, b = node.plan(p, planner, tm['timeout_s'])
                        srv.append(a)
                        cli.append(b)
                    pf = ''
                    if ok:
                        n_found += 1
                        f = path_file(args.results, name, planner, p['pair_id'])
                        rel(f).parent.mkdir(parents=True, exist_ok=True)
                        np.save(rel(f), path)
                        pf = str(f)
                    srv = [v for v in srv if not math.isnan(v)]
                    append_raw(raw, {'config': name, 'pair_id': p['pair_id'], 'planner': planner, 'impl': 'cpp',
                                     'found': int(ok), 't_server_ms': fmt(statistics.median(srv)) if srv else '',
                                     't_client_ms': fmt(statistics.median(cli)),
                                     'n_poses': 0 if path is None else len(path), 'path_file': pf})
                node.get_logger().info(f'[{name}] {planner}: {n_found}/{len(todo)} tìm được đường')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
