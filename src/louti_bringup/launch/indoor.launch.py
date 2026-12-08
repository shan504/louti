"""Independent sensors and LIO; never starts a route or arms motors."""
from pathlib import Path
import uuid
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from louti_bringup.configuration import robot_config


def setup(context):
    cfg=robot_config(LaunchConfiguration('config_file').perform(context))
    lio=yaml.safe_load(Path(cfg['fastlio_config_file']).read_text())['/**']['ros__parameters']
    mapping=lio['mapping']
    tf=[('/tf','/louti/tf'),('/tf_static','/louti/tf_static')]
    driver=Node(package='livox_ros_driver2',executable='livox_ros_driver2_node',
        name='louti_livox_driver',output='screen',parameters=[{
            'xfer_format':1,'multi_topic':0,'data_src':0,'publish_freq':20.0,
            'output_data_type':0,'frame_id':'louti_lidar',
            'user_config_path':cfg['livox_config_file'],
        }],remappings=[('/livox/lidar','/louti/raw/lidar'),('/livox/imu','/louti/raw/imu')])
    clock=Node(package='louti_bringup',executable='sensor_clock',output='screen')
    lio_node=Node(package='fast_lio',executable='fastlio_mapping',name='laserMapping',
        namespace='louti/lio',output='screen',parameters=[cfg['fastlio_config_file'],{
            'map_file_path':'/runtime/maps/lio_window_'+str(uuid.uuid4())+'.pcd',
        }],remappings=tf+[
            ('/Odometry','/louti/lio/odometry'),
            ('/cloud_registered','/louti/lio/cloud_registered'),
            ('/cloud_registered_body','/louti/lio/cloud_body'),
            ('/cloud_effected','/louti/lio/cloud_effected'),
            ('/Laser_map','/louti/lio/map'),('/path','/louti/lio/path'),
        ])
    adapter=Node(package='louti_bringup',executable='body_adapter',output='screen',parameters=[{
        'body_from_lidar_file':cfg['body_from_lidar_file'],
        'imu_from_lidar_translation':[float(v) for v in mapping['extrinsic_T']],
        'imu_from_lidar_rotation':[float(v) for v in mapping['extrinsic_R']],
    }])
    gate=Node(package='louti_bringup',executable='control_gate',output='screen',parameters=[{
        key:cfg[key] for key in ('max_vx','max_vy','max_yaw')
    }])
    nodes=[driver,clock,lio_node,adapter,gate]
    # A dead essential process cannot leave a partially functioning runtime.
    handlers=[RegisterEventHandler(OnProcessExit(target_action=n,
        on_exit=[EmitEvent(event=Shutdown(reason='Indoor essential process exited'))])) for n in nodes]
    return handlers+nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file',default_value='/project-config/local/robot.yaml'),
        OpaqueFunction(function=setup),
    ])
