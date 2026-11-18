"""Robot giao thuốc (digital twin, URDF từ CAD) trong AWS Hospital World: Gazebo + robot_state_publisher + RViz.

    ros2 launch robot_model/launch/hospital_sim.launch.py                    # robot ở (0, 11.9), có giao diện
    ros2 launch robot_model/launch/hospital_sim.launch.py gui:=false rviz:=false
    ros2 launch robot_model/launch/hospital_sim.launch.py gui:=false rviz:=false robot:=false   # chỉ world (tạo bản đồ)
    ros2 launch robot_model/launch/hospital_sim.launch.py world:=W.world model_path:=P1:P2 x:=.. y:=..   # world khác
Lái thử: python3 step_a_screening/scripts/teleop_hold.py
Toạ độ là khung world của Gazebo, trùng khung của step_a_screening/maps/hospital.yaml.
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
MODEL = os.path.dirname(HERE)
PROJECT = os.path.dirname(MODEL)
WORLD_DIR = os.path.join(PROJECT, 'third_party', 'aws-robomaker-hospital-world')


def robot_description():
    # HOSPITAL_ROBOT_URDF: dùng URDF khác (thử tham số) thay cho bản chính
    path = os.environ.get('HOSPITAL_ROBOT_URDF') or os.path.join(MODEL, 'urdf', 'hospital_robot.urdf')
    with open(path, encoding='utf-8') as f:
        return f.read().replace('@MESH_DIR@', os.path.join(MODEL, 'meshes'))


def model_path():
    parts = [os.environ.get('GAZEBO_MODEL_PATH', ''), '/usr/share/gazebo-11/models',
             os.path.join(WORLD_DIR, 'models'), os.path.join(WORLD_DIR, 'fuel_models')]
    return ':'.join(p for p in parts if p)


def gazebo(context):
    """world / model_path để trống -> AWS Hospital World và các mô hình của nó (bản đồ 1)."""
    world = LaunchConfiguration('world').perform(context) or os.path.join(WORLD_DIR, 'worlds', 'hospital.world')
    if not os.path.isfile(world):
        raise RuntimeError(f'Không có world {world}. Bản đồ 1: chạy step_a_screening/docker/setup_hospital_world.sh.')
    return [SetEnvironmentVariable('GAZEBO_MODEL_PATH', LaunchConfiguration('model_path').perform(context) or model_path()),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
                launch_arguments={'world': world, 'gui': LaunchConfiguration('gui'), 'verbose': 'false'}.items())]


def generate_launch_description():
    sim = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='11.9'),       # chỗ thoáng nhất bản đồ (cách vật cản 4.2 m)
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('robot', default_value='true'),
        DeclareLaunchArgument('world', default_value='', description='trống = AWS Hospital World'),
        DeclareLaunchArgument('model_path', default_value='', description='GAZEBO_MODEL_PATH; trống = mô hình AWS'),
        SetEnvironmentVariable('GAZEBO_RESOURCE_PATH', os.environ.get('GAZEBO_RESOURCE_PATH', '/usr/share/gazebo-11')),
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        OpaqueFunction(function=gazebo),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description(), **sim}],
             condition=IfCondition(LaunchConfiguration('robot'))),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             condition=IfCondition(LaunchConfiguration('robot')),
             arguments=['-entity', 'hospital_robot', '-topic', 'robot_description',
                        '-x', LaunchConfiguration('x'), '-y', LaunchConfiguration('y'), '-z', '0.01',
                        '-Y', LaunchConfiguration('yaw')]),
        Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(MODEL, 'rviz', 'robot.rviz')], parameters=[sim]),
    ])
