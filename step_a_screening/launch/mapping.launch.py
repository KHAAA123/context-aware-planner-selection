"""Quét bản đồ AWS Hospital World: Gazebo + TurtleBot3 Waffle (LiDAR nâng tầm xa lên 12 m như RPLIDAR A1)
+ SLAM Toolbox + RViz. Lái robot bằng teleop ở terminal khác rồi lưu bản đồ.

    ros2 launch launch/mapping.launch.py                 # mặc định: robot ở (0, -3), có giao diện
    ros2 launch launch/mapping.launch.py gui:=false rviz:=false   # chạy không giao diện
    ros2 launch launch/mapping.launch.py gui:=false rviz:=false slam:=false   # cho scripts/auto_map.py
Lưu bản đồ (terminal khác):
    ros2 run nav2_map_server map_saver_cli -f maps/hospital --ros-args -p use_sim_time:=true

Robot dùng để quét là TurtleBot3 Waffle, chỉ để tạo bản đồ; robot giao thuốc 0.46 m dùng ở Bước B.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
WORLD_DIR = os.path.join(PROJECT, 'third_party', 'aws-robomaker-hospital-world')
TB3 = get_package_share_directory('turtlebot3_gazebo')


def model_path():
    parts = [os.environ.get('GAZEBO_MODEL_PATH', ''), '/usr/share/gazebo-11/models',
             os.path.join(WORLD_DIR, 'models'), os.path.join(WORLD_DIR, 'fuel_models'),
             os.path.join(TB3, 'models')]
    return ':'.join(p for p in parts if p)


def spawn_robot(context):
    rng = LaunchConfiguration('lidar_range').perform(context)
    src = os.path.join(TB3, 'models', 'turtlebot3_waffle', 'model.sdf')
    with open(src, encoding='utf-8') as f:
        sdf = f.read()
    if '<max>3.5</max>' not in sdf:
        raise RuntimeError('Không tìm thấy <max>3.5</max> trong model.sdf của TurtleBot3')
    out_dir = '/tmp/turtlebot3_waffle_lidar'
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'model.sdf')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(sdf.replace('<max>3.5</max>', f'<max>{rng}</max>'))
    return [Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
                 arguments=['-entity', 'tb3', '-file', out,
                            '-x', LaunchConfiguration('x').perform(context),
                            '-y', LaunchConfiguration('y').perform(context),
                            '-z', '0.01', '-Y', LaunchConfiguration('yaw').perform(context)])]


def generate_launch_description():
    world = os.path.join(WORLD_DIR, 'worlds', 'hospital.world')
    if not os.path.isfile(world):
        raise RuntimeError('Chưa có world. Chạy docker/setup_hospital_world.sh trước.')
    use_sim = {'use_sim_time': 'true'}
    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='-3.0'),
        DeclareLaunchArgument('yaw', default_value='-1.5708'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('lidar_range', default_value='12.0'),
        DeclareLaunchArgument('slam', default_value='true'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', model_path()),
        SetEnvironmentVariable('GAZEBO_RESOURCE_PATH',
                               os.environ.get('GAZEBO_RESOURCE_PATH', '/usr/share/gazebo-11')),
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        SetEnvironmentVariable('TURTLEBOT3_MODEL', 'waffle'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
            launch_arguments={'world': world, 'gui': LaunchConfiguration('gui'), 'verbose': 'false'}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(TB3, 'launch', 'robot_state_publisher.launch.py')),
            launch_arguments=use_sim.items()),
        OpaqueFunction(function=spawn_robot),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
            launch_arguments=use_sim.items(), condition=IfCondition(LaunchConfiguration('slam'))),
        Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(get_package_share_directory('nav2_bringup'), 'rviz',
                                           'nav2_default_view.rviz')],
             parameters=[{'use_sim_time': True}]),
    ])
