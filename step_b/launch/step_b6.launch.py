"""B6 (step_b/PREREG_B6.md): như step_b.launch.py (Gazebo + AMCL + planner_server + controller RPP + velocity_smoother,
không sửa), cộng bt_navigator và behavior_server của Nav2 Humble để chạy cây hành vi mặc định
navigate_to_pose_w_replanning_and_recovery (vạch lại 1 Hz bằng CÙNG planner, phục hồi: xoá costmap, quay, chờ, lùi).
Hai nút thêm có lifecycle manager riêng (không đụng danh sách nút của step_b.launch.py).

    ros2 launch step_b/launch/step_b6.launch.py params:=step_b/config/nav2_step_b6.yaml map:=M.yaml map_loc:=L.yaml ...
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
STEP_B = os.path.dirname(HERE)
PROJECT = os.path.dirname(STEP_B)
MAPS = os.path.join(PROJECT, 'step_a_screening', 'maps')
PARAMS = os.path.join(STEP_B, 'config', 'nav2_step_b6.yaml')
ARGS = {'gui': 'false', 'params': PARAMS, 'rviz': 'false', 'world': '', 'model_path': '',
        'map': os.path.join(MAPS, 'hospital.yaml'), 'map_loc': os.path.join(MAPS, 'hospital_loc.yaml'),
        'x': '0.0', 'y': '11.9', 'yaw': '0.0'}


def generate_launch_description():
    sim = {'use_sim_time': True}
    params = LaunchConfiguration('params')
    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(HERE, 'step_b.launch.py')),
        launch_arguments={k: LaunchConfiguration(k) for k in ARGS}.items())
    extra = [
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server', output='screen',
             parameters=[params], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', output='screen',
             parameters=[params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_b6',
             output='screen', parameters=[{**sim, 'autostart': True, 'node_names': ['behavior_server', 'bt_navigator'],
                                           'bond_timeout': 10.0}]),
    ]
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] +
                             [base, TimerAction(period=15.0, actions=extra)])
