"""Start only SCAN and route validation; preserve the running LIO origin."""
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from louti_bringup.configuration import robot_config
from louti_bringup.routes import load_route


def setup(context):
    cfg=robot_config(LaunchConfiguration('config_file').perform(context))
    route_file=LaunchConfiguration('route_file').perform(context)
    route=load_route(route_file)
    share=Path(get_package_share_directory('scan_planner'))
    params=yaml.safe_load((share/'config/planner.yaml').read_text())['scan_planner_node']['ros__parameters']
    params.update({
        'fsm.navi_mode':2,
        'require_execution_enabled':True,'execution_enabled_timeout_sec':.5,
        'fsm.waypoint_tolerance':.12,'fsm.odom_timeout_sec':.3,
        # First point is the surveyed start; guard requires robot there. Avoid
        # a zero-length initial spline by planning toward the second point.
        'fsm.waypoints':[float(x) for p in route['body_waypoints'][1:] for x in p],
        'fsm.planning_horizon':2.0,'manager.planning_horizon':2.0,
        'manager.max_vel':cfg['max_vx'],'optimization.max_vel':cfg['max_vx'],
        'manager.max_acc':.3,'optimization.max_acc':.3,'manager.min_plan_distance':.02,
        'manager.feasibility_tolerance':0.0,
        'optimization.vel_tolerance':0.0,'optimization.acc_tolerance':0.0,
        'grid_map.frame_id':'louti_world','grid_map.sliding_map_frame_id':'louti_sliding',
        'grid_map.ground_height':-3.0,'grid_map.body_height':cfg['body_height_m'],
        'grid_map.cloud_is_world':True,'grid_map.need_extrinsic':False,
        'grid_map.sensor_type':'lidar',
    })
    common=[('execution_enabled','/louti/armed'),('body_pose','/louti/body_odom'),('sensor_pose','/louti/sensor_odom'),
            ('cloud','/louti/lio/cloud_world'),('/tf','/louti/tf'),('/tf_static','/louti/tf_static')]
    planner=Node(package='scan_planner',executable='scan_planner_node',name='scan_planner_node',
                 namespace='louti',parameters=[params],remappings=common,output='screen')
    controller=Node(package='scan_planner',executable='closed_loop_controller',name='closed_loop_controller',
        namespace='louti',output='screen',remappings=common+[('cmd_vel','/louti/cmd_vel')],parameters=[{
            'max_vx':cfg['max_vx'],'max_vy':cfg['max_vy'],'max_vyaw':cfg['max_yaw'],
            'expected_odom_frame':'louti_world','odom_timeout_sec':.3,
            'require_execution_enabled':True,'execution_enabled_timeout_sec':.5,
            'time_forward':.25,'heading_error_threshold':.5,
            'kp_pos':.8,'kp_yaw':1.,'finish_dist':.08,
        }])
    guard=Node(package='louti_bringup',executable='route_guard',output='screen',parameters=[{
        'route_file':route_file,'corridor_radius_m':cfg['corridor_radius_m'],
        'start_tolerance_m':cfg['start_tolerance_m'],
    }])
    nodes=[guard,planner,controller]
    handlers=[RegisterEventHandler(OnProcessExit(target_action=n,
        on_exit=[EmitEvent(event=Shutdown(reason='Indoor navigation process exited'))])) for n in nodes]
    return handlers+nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file',default_value='/project-config/local/robot.yaml'),
        DeclareLaunchArgument('route_file'),OpaqueFunction(function=setup),
    ])
