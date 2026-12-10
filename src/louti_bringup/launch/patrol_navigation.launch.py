"""SCAN path execution behind the patrol arbiter and the existing Go2 gate."""
from pathlib import Path
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from louti_bringup.configuration import robot_config, patrol_collision_radius


def setup(context):
    cfg = robot_config(LaunchConfiguration('config_file').perform(context))
    route = yaml.safe_load(Path(LaunchConfiguration('route_file').perform(context)).read_text())
    points = np.asarray(route['body_waypoints'], dtype=float)
    if (route.get('schema') != 1 or route.get('frame') != 'louti_world'
            or not route.get('session_id') or not route.get('map_id')
            or points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 10000
            or not np.isfinite(points).all()
            or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) > .6)):
        raise ValueError('Invalid current-session patrol route')
    share = Path(get_package_share_directory('scan_planner'))
    params = yaml.safe_load((share/'config/planner.yaml').read_text())['scan_planner_node']['ros__parameters']
    params.update({
        'fsm.navi_mode': 2, 'require_execution_enabled': True,
        'execution_enabled_timeout_sec': .25, 'fsm.waypoint_tolerance': .12,
        'fsm.odom_timeout_sec': .3,
        'fsm.waypoints': [float(v) for p in points[1:] for v in p],
        'fsm.planning_horizon': 2., 'manager.planning_horizon': 2.,
        'manager.max_vel': cfg['max_vx'], 'optimization.max_vel': cfg['max_vx'],
        'manager.max_acc': .3, 'optimization.max_acc': .3,
        'manager.min_plan_distance': .02, 'manager.feasibility_tolerance': 0.,
        'optimization.vel_tolerance': 0., 'optimization.acc_tolerance': 0.,
        'grid_map.frame_id': 'louti_world', 'grid_map.sliding_map_frame_id': 'louti_sliding',
        'grid_map.ground_height': float(points[:, 2].min()-2.),
        'grid_map.body_height': cfg['body_height_m'], 'grid_map.cloud_is_world': True,
        'grid_map.double_cylinder_radius': patrol_collision_radius(route),
        'grid_map.need_extrinsic': False, 'grid_map.sensor_type': 'lidar',
    })
    common = [('execution_enabled', '/louti/patrol/execution_enabled'),
              ('body_pose', '/louti/body_odom'), ('sensor_pose', '/louti/sensor_odom'),
              ('cloud', '/louti/lio/cloud_world'), ('/tf', '/louti/tf'), ('/tf_static', '/louti/tf_static')]
    planner = Node(package='scan_planner', executable='scan_planner_node', name='scan_planner_node',
        namespace='louti', parameters=[params], remappings=common, output='screen')
    controller = Node(package='scan_planner', executable='closed_loop_controller', name='closed_loop_controller',
        namespace='louti', output='screen', remappings=common+[('cmd_vel', '/louti/patrol/scan_cmd')],
        parameters=[{'max_vx': cfg['max_vx'], 'max_vy': cfg['max_vy'], 'max_vyaw': cfg['max_yaw'],
                     'expected_odom_frame': 'louti_world', 'odom_timeout_sec': .3,
                     'require_execution_enabled': True, 'execution_enabled_timeout_sec': .25,
                     'time_forward': .25, 'heading_error_threshold': .5, 'kp_pos': .8,
                     'kp_yaw': 1., 'finish_dist': .08}])
    # Mission owns /louti/route_valid and /louti/cmd_vel. Do not launch another
    # route_guard or connect SCAN directly to the robot gate here.
    return [RegisterEventHandler(OnProcessExit(target_action=node,
                on_exit=[EmitEvent(event=Shutdown(reason='Patrol SCAN process exited'))]))
            for node in (planner, controller)] + [planner, controller]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('config_file', default_value='/project-config/local/robot.yaml'),
                              DeclareLaunchArgument('route_file'), OpaqueFunction(function=setup)])
