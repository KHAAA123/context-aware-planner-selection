"""Gazebo Classic với bản đồ 3 (bệnh viện tự dựng, map3_hospital/world/hospital3.world), không robot: cho auto_map3d.py.

    ROS_DOMAIN_ID=46 GAZEBO_MASTER_URI=http://localhost:11347 \\
        ros2 launch map3_hospital/launch/hospital3_world.launch.py
(Chạy ở domain/cổng riêng để không đụng các Gazebo khác.)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.realpath(__file__))
MAP3 = os.path.dirname(HERE)
PROJECT = os.path.dirname(MAP3)
WORLD = os.path.join(MAP3, 'world', 'hospital3.world')
MODEL_PATHS = [os.path.join(PROJECT, 'third_party', 'aws-robomaker-hospital-world', 'fuel_models'),
               os.path.join(PROJECT, 'map2_clinic', 'world', 'fuel_models'),
               '/usr/share/gazebo-11/models']


def generate_launch_description():
    if not os.path.isfile(WORLD):
        raise RuntimeError('Chưa có world: chạy map3_hospital/scripts/build_world.py')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', ':'.join(MODEL_PATHS)),
        SetEnvironmentVariable('GAZEBO_RESOURCE_PATH', os.environ.get('GAZEBO_RESOURCE_PATH', '/usr/share/gazebo-11')),
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
            launch_arguments={'world': WORLD, 'gui': LaunchConfiguration('gui'), 'verbose': 'false'}.items()),
    ])
