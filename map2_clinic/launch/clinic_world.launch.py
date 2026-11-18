"""Gazebo Classic với Open-RMF Clinic tầng L1 (bản đồ 2), không robot: dùng cho auto_map3d.py.

    ROS_DOMAIN_ID=44 GAZEBO_MASTER_URI=http://localhost:11346 \\
        ros2 launch map2_clinic/launch/clinic_world.launch.py
(Chạy ở domain/cổng riêng để không đụng Gazebo của thí nghiệm bản đồ 1.)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.realpath(__file__))
MAP2 = os.path.dirname(HERE)
WORLD = os.path.join(MAP2, 'world', 'clinic_L1.world')


def generate_launch_description():
    if not os.path.isfile(WORLD):
        raise RuntimeError('Chưa có world: chạy map2_clinic/scripts/make_l1_world.py')
    paths = [os.path.join(MAP2, 'world', 'models'), os.path.join(MAP2, 'world', 'fuel_models'),
             '/usr/share/gazebo-11/models']
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', ':'.join(paths)),
        SetEnvironmentVariable('GAZEBO_RESOURCE_PATH', os.environ.get('GAZEBO_RESOURCE_PATH', '/usr/share/gazebo-11')),
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
            launch_arguments={'world': WORLD, 'gui': LaunchConfiguration('gui'), 'verbose': 'false'}.items()),
    ])
