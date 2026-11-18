"""Bước A: map_server + planner_server + TF tĩnh map->odom->base_link (robot không di chuyển).

    source ../nav2_ws/install/setup.bash     # plugin C++ Voronoi, FM2 (hospital_planners)
    ros2 launch launch/step_a.launch.py map:=$PWD/maps/hospital.yaml
    ros2 launch launch/step_a.launch.py map:=... params:=$PWD/config/nav2_jetson_foxy.yaml   # trên Jetson
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)


def lattice_primitives():
    """Primitives mẫu của nav2_smac_planner: robot vi sai, ô 5 cm. Trả về '' nếu không có (vd. Foxy)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory('nav2_smac_planner')
    except Exception:
        return ''
    path = os.path.join(share, 'sample_primitives', '5cm_resolution', '0.5m_turning_radius', 'diff', 'output.json')
    return path if os.path.isfile(path) else ''


def generate_launch_description():
    map_yaml = LaunchConfiguration('map')
    params = LaunchConfiguration('params')
    primitives = lattice_primitives()

    planner_params = [params]
    if primitives:
        planner_params.append({'Lattice.lattice_filepath': primitives})

    return LaunchDescription([
        DeclareLaunchArgument('map', description='Đường dẫn tuyệt đối tới file .yaml của bản đồ'),
        DeclareLaunchArgument('params', default_value=os.path.join(ROOT, 'config', 'nav2_step_a.yaml')),
        LogInfo(msg='Lattice primitives: ' + (primitives or 'KHÔNG TÌM THẤY - Lattice sẽ không chạy')),
        # Dạng tham số vị trí cũ để chạy được trên cả Foxy và Humble.
        Node(package='tf2_ros', executable='static_transform_publisher', name='tf_map_odom',
             arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom']),
        Node(package='tf2_ros', executable='static_transform_publisher', name='tf_odom_base',
             arguments=['0', '0', '0', '0', '0', '0', 'odom', 'base_link']),
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[params, {'yaml_filename': map_yaml}]),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=planner_params),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_step_a',
             output='screen',
             parameters=[{'use_sim_time': False, 'autostart': True,
                          'node_names': ['map_server', 'planner_server']}]),
    ])
