#!/usr/bin/env python3
"""Node ROS 2 "path_selector": bộ chọn đường theo bối cảnh (H1) đặt trước controller của Nav2.

Action server `select_path` (nav2_msgs/action/ComputePathToPose, trường planner_id bị bỏ qua):
  1. gọi planner_server (`compute_path_to_pose`) với từng ứng viên trong step_b/config/selector.yaml;
  2. tính L, d_min, d_mean, n_turn của mỗi đường trên bản đồ lập kế hoạch (như Bước A);
  3. trọng số w(c) theo bối cảnh hiện tại c = (u, f, rho), lọc d_min >= d_safe, TOPSIS -> trả về đường được chọn.
Bối cảnh: tham số `context` [u, f, rho] hoặc topic /selector/context (std_msgs/Float32MultiArray, 3 số).
Mỗi quyết định được phát trên /selector/decision (std_msgs/String, JSON) để ghi log.

    ros2 run ... hoặc: python3 step_b/scripts/path_selector_node.py --ros-args -p use_sim_time:=true
"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import rclpy
from nav2_msgs.action import ComputePathToPose
from rclpy.action import ActionClient, ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from common import GridMap, params  # noqa: E402
from context_selector import ContextSelector  # noqa: E402
from metrics import resample, turn_stats  # noqa: E402


class PathSelector(Node):
    def __init__(self):
        super().__init__('path_selector')
        self.declare_parameter('context', [0.0, 0.0, 0.0])
        self.declare_parameter('map_yaml', str(ROOT / 'step_a_screening' / 'maps' / 'hospital.yaml'))
        self.declare_parameter('planner_timeout_s', 10.0)
        self.sel = ContextSelector()
        self.gm = GridMap(self.get_parameter('map_yaml').value)
        self.mp = params()['metrics']
        self.context = list(self.get_parameter('context').value)
        cb = ReentrantCallbackGroup()
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose', callback_group=cb)
        self.server = ActionServer(self, ComputePathToPose, 'select_path', self.execute, callback_group=cb)
        self.create_subscription(Float32MultiArray, '/selector/context', self.on_context, 10, callback_group=cb)
        self.decision_pub = self.create_publisher(String, '/selector/decision', 10)
        self.add_on_set_parameters_callback(self.on_params)
        self.get_logger().info(f'path_selector: ứng viên {self.sel.candidates}, chuẩn hoá {self.sel.norm}')

    def on_context(self, msg):
        if len(msg.data) == 3:
            self.context = [float(v) for v in msg.data]

    def on_params(self, ps):
        from rcl_interfaces.msg import SetParametersResult
        for p in ps:
            if p.name == 'context' and len(p.value) == 3:
                self.context = [float(v) for v in p.value]
        return SetParametersResult(successful=True)

    def call_planner(self, req, planner_id):
        g = ComputePathToPose.Goal()
        g.start, g.goal, g.use_start, g.planner_id = req.start, req.goal, req.use_start, planner_id
        done = threading.Event()
        box = {}

        def on_result(fut):
            box['res'] = fut.result()
            done.set()

        def on_goal(fut):
            h = fut.result()
            if h is None or not h.accepted:
                done.set()
                return
            h.get_result_async().add_done_callback(on_result)

        self.planner.send_goal_async(g).add_done_callback(on_goal)
        done.wait(self.get_parameter('planner_timeout_s').value)
        r = box.get('res')
        if r is None or len(r.result.path.poses) < 2:
            return None
        return r.result

    def path_metrics(self, path):
        pts = np.array([[p.pose.position.x, p.pose.position.y] for p in path.poses])
        pts, length = resample(pts, self.mp['resample_step_m'])
        clr = self.gm.clearance(pts[:, 0], pts[:, 1])
        n_turn, _ = turn_stats(pts, self.mp['resample_step_m'], self.mp['turn_window_m'], self.mp['turn_threshold_deg'])
        return {'L': length, 'd_min': float(clr.min()), 'd_mean': float(clr.mean()), 'n_turn': n_turn}

    def execute(self, goal_handle):
        req = goal_handle.request
        u, f, rho = self.context
        results, rows = {}, {}
        for name in self.sel.candidates:
            r = self.call_planner(req, name)
            if r is not None:
                results[name] = r
                rows[name] = self.path_metrics(r.path)
        out = ComputePathToPose.Result()
        if not rows:
            goal_handle.abort()
            return out
        d = self.sel.select(rows, u, f, rho)
        out.path = results[d['chosen']].path
        out.planning_time = results[d['chosen']].planning_time
        self.decision_pub.publish(String(data=json.dumps({
            'context': [u, f, rho], 'chosen': d['chosen'], 'why': d['why'],
            'weights': [round(float(x), 4) for x in d['weights']],
            'scores': {k: float(v) for k, v in d['scores'].items()},
            'metrics': {k: {m: round(float(v), 4) for m, v in rows[k].items()} for k in rows}})))
        goal_handle.succeed()
        return out


def main():
    rclpy.init()
    node = PathSelector()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
