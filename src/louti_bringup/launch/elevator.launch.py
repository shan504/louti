"""Elevator-LIO + existing independent SCAN/Go2 interfaces; starts disarmed."""
from pathlib import Path
import math
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from louti_bringup.configuration import robot_config, motion_profile
from louti_bringup.sensor_timing import sensor_timing


def driver_frequency(runtime_path):
    """Use the same immutable per-run YAML as LIO, including replay's 10 Hz."""
    runtime = yaml.safe_load(Path(runtime_path).read_text())
    frequency = float(runtime['pub']['lidar_frequency'])
    if not math.isfinite(frequency) or not .5 <= frequency <= 100.:
        raise ValueError('Configured LiDAR frequency is outside the driver range')
    return frequency


def setup(context):
    profile = LaunchConfiguration('runtime_profile').perform(context)
    cfg = motion_profile(robot_config(LaunchConfiguration('config_file').perform(context)), profile)
    timing = sensor_timing(profile)
    mapping = yaml.safe_load(Path(cfg['fastlio_config_file']).read_text())['/**']['ros__parameters']['mapping']
    mount = __import__('json').loads(Path(cfg['body_from_lidar_file']).read_text())
    frame = mount.get('child', mount.get('child_frame_id', '')).lstrip('/')
    if not frame:
        raise ValueError('Actual LiDAR calibration frame is required')
    frequency = driver_frequency(Path(get_package_share_directory('lio')) / 'yaml/runtime/stairs.yaml')
    driver = Node(package='livox_ros_driver2', executable='livox_ros_driver2_node',
        name='louti_livox_driver', output='screen', parameters=[{
            'xfer_format': 1, 'multi_topic': 0, 'data_src': 0, 'publish_freq': frequency,
            'output_data_type': 0, 'frame_id': frame,
            'user_config_path': '/project-config/local/elevator/livox.json',
        }], remappings=[('/livox/lidar', '/louti/raw/lidar'), ('/livox/imu', '/louti/raw/imu')])
    clock = Node(package='louti_bringup', executable='sensor_clock', output='screen',
        parameters=[{'stream_timeout_sec': timing.raw_stream_timeout}])
    lio = Node(package='lio', executable='lio', name='louti_elevator_lio', output='screen',
        sigterm_timeout='50', sigkill_timeout='5',
        parameters=[{'config_path': 'root_config.yaml', 'world_frame': 'louti_world',
                     'imu_frame': 'louti_imu', 'lidar_frame': 'louti_lidar',
                     'body_frame': 'louti_elevator_body',
                     'registered_cloud_topic': '/louti/lio/cloud_registered'}],
        remappings=[('/tf', '/louti/tf'), ('/tf_static', '/louti/tf_static'),
                    ('~/path_topic_name', '/louti/lio/path')])
    adapter = Node(package='louti_bringup', executable='body_adapter', output='screen', parameters=[{
        'odom_timeout_sec': timing.odom,
        'body_from_lidar_file': cfg['body_from_lidar_file'],
        'imu_from_lidar_translation': [float(v) for v in mapping['extrinsic_T']],
        'imu_from_lidar_rotation': [float(v) for v in mapping['extrinsic_R']],
    }])
    gate = Node(package='louti_bringup', executable='control_gate', output='screen', parameters=[{
        **{key: cfg[key] for key in ('max_vx', 'max_vy', 'max_yaw')},
        'odom_timeout_sec': timing.odom, 'cloud_timeout_sec': timing.cloud,
    }])
    nodes = [driver, clock, lio, adapter, gate]
    handlers = [RegisterEventHandler(OnProcessExit(target_action=node,
        on_exit=[EmitEvent(event=Shutdown(reason='Indoor essential process exited'))])) for node in nodes]
    return handlers + nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='/project-config/local/robot.yaml'),
        DeclareLaunchArgument('runtime_profile', default_value='mapping'),
        OpaqueFunction(function=setup),
    ])
