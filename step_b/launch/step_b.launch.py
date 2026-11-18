"""Bước B: Gazebo (AWS Hospital World + robot digital twin) + Nav2 (AMCL, planner_server, controller RPP,
velocity_smoother). Không có bt_navigator: script chạy thí nghiệm gọi trực tiếp ComputePathToPose rồi FollowPath.

    source nav2_ws/install/setup.bash          # plugin FM2, Voronoi
    ros2 launch step_b/launch/step_b.launch.py              # không giao diện
    ros2 launch step_b/launch/step_b.launch.py gui:=true rviz:=true
    ros2 launch step_b/launch/step_b.launch.py world:=W.world model_path:=P1:P2 map:=M.yaml map_loc:=L.yaml x:=.. y:=..
(mặc định: AWS Hospital World + step_a_screening/maps/hospital.yaml, hospital_loc.yaml, robot ở (0, 11.9))
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
STEP_B = os.path.dirname(HERE)
PROJECT = os.path.dirname(STEP_B)
MAPS = os.path.join(PROJECT, 'step_a_screening', 'maps')
PARAMS = os.path.join(STEP_B, 'config', 'nav2_step_b.yaml')


def generate_launch_description():
    sim = {'use_sim_time': True}
    nodes = ['map_server', 'map_server_loc', 'amcl', 'planner_server', 'controller_server', 'velocity_smoother']
    sim_args = {k: LaunchConfiguration(k) for k in ('gui', 'rviz', 'x', 'y', 'yaw', 'world', 'model_path')}
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('params', default_value=PARAMS, description='tham số Nav2 (mặc định: RPP)'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('world', default_value='', description='trống = AWS Hospital World'),
        DeclareLaunchArgument('model_path', default_value='', description='trống = mô hình AWS'),
        DeclareLaunchArgument('map', default_value=os.path.join(MAPS, 'hospital.yaml')),
        DeclareLaunchArgument('map_loc', default_value=os.path.join(MAPS, 'hospital_loc.yaml')),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='11.9'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(PROJECT, 'robot_model', 'launch', 'hospital_sim.launch.py')),
            launch_arguments=sim_args.items()),
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[LaunchConfiguration('params'), {'yaml_filename': LaunchConfiguration('map')}]),
        Node(package='nav2_map_server', executable='map_server', name='map_server_loc', output='screen',
             parameters=[LaunchConfiguration('params'), {'yaml_filename': LaunchConfiguration('map_loc')}],
             remappings=[('map', 'map_loc')]),
        Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen', parameters=[LaunchConfiguration('params')],
             remappings=[('map', 'map_loc')]),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=[LaunchConfiguration('params')]),
        Node(package='nav2_controller', executable='controller_server', name='controller_server', output='screen',
             parameters=[LaunchConfiguration('params')], remappings=[('cmd_vel', 'cmd_vel_nav')]),
        Node(package='nav2_velocity_smoother', executable='velocity_smoother', name='velocity_smoother',
             output='screen', parameters=[LaunchConfiguration('params')],
             remappings=[('cmd_vel', 'cmd_vel_nav'), ('cmd_vel_smoothed', 'cmd_vel')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_step_b',
             output='screen', parameters=[{**sim, 'autostart': True, 'node_names': nodes, 'bond_timeout': 10.0}]),
    ])
