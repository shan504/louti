"""ROS private-command adapter for continuous recorded survey replay.

This process never publishes final motor commands or calls the arm service.
The patrol mission and existing hardware gate retain those responsibilities.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import yaml

from .configuration import robot_config, patrol_collision_radius, motion_profile, replay_collision_checks
from .sensor_timing import sensor_timing, odometry_problem
from .patrol_localization import cloud_header
from .survey_follower import ObstacleCloud, SurveyFollower


def cloud_xyz(message):
    """Decode all XYZ fields including row padding, with a bounded allocation."""
    width, height, step, row = int(message.width), int(message.height), int(message.point_step), int(message.row_step)
    if (not 0 < width*height <= 500000 or not 0 < step <= 1024
            or row < width*step or len(message.data) < row*height or len(message.data) > 64*1024*1024):
        raise ValueError('实时点云结构或大小无效')
    fields = {field.name: field for field in message.fields}
    formats, offsets = [], []
    endian = '>' if message.is_bigendian else '<'
    for name in ('x', 'y', 'z'):
        field = fields.get(name)
        if field is None or field.count != 1 or field.datatype not in (7, 8):
            raise ValueError('实时点云缺少有效 XYZ 字段')
        size = 4 if field.datatype == 7 else 8
        if not 0 <= field.offset <= step-size:
            raise ValueError('实时点云字段偏移无效')
        formats.append(endian+('f4' if size == 4 else 'f8'))
        offsets.append(field.offset)
    dtype = np.dtype({'names': ['x', 'y', 'z'], 'formats': formats, 'offsets': offsets, 'itemsize': step})
    values = np.ndarray((height, width), dtype=dtype, buffer=memoryview(message.data), strides=(row, step))
    return np.column_stack([values[name].reshape(-1) for name in ('x', 'y', 'z')])


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route-file', required=True, type=Path)
    parser.add_argument('--config', required=True)
    options, ros_args = parser.parse_known_args(args)
    route = yaml.safe_load(options.route_file.read_text())
    if (not isinstance(route, dict) or route.get('schema') != 1 or route.get('frame') != 'louti_world'
            or not isinstance(route.get('session_id'), str) or not route['session_id']):
        raise ValueError('回放路线必须属于明确的当前 LIO 会话')
    cfg = motion_profile(robot_config(options.config), 'replay')
    timing = sensor_timing('replay')
    radius = patrol_collision_radius(route)
    physical_radius = float(route.get('footprint_radius_m', .22))
    collision_check_enabled = replay_collision_checks(os.environ.get('LOUTI_REPLAY_COLLISION_MODE', 'checked'))
    if route.get('collision_check_enabled', True) is not collision_check_enabled:
        raise ValueError('Execution route collision mode differs from this operator-selected session')
    core = SurveyFollower(route['body_waypoints'], max_speed=cfg['max_vx'], max_yaw=cfg['max_yaw'],
        body_height=cfg['body_height_m'], physical_radius=physical_radius,
        obstacle_margin=radius-physical_radius, corridor=cfg['corridor_radius_m'],
        collision_check_enabled=collision_check_enabled)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Bool, String

    rclpy.init(args=ros_args)

    class ReplayFollower(Node):
        def __init__(self):
            super().__init__('louti_survey_replay_follower')
            self.session = None
            self.pose, self.yaw = None, 0.
            self.pose_stamp, self.pose_rx = 0., -math.inf
            self.enabled, self.enabled_rx = False, -math.inf
            self.pending, self.future, self.obstacles = None, None, None
            self.cloud_stamp, self.cloud_rx = 0., -math.inf
            self.processed_stamp, self.processed_rx, self.processed_at = 0., -math.inf, -math.inf
            self.cloud_error = '等待新鲜实时点云'
            self.last_submit, self.last_status = -math.inf, -math.inf
            self.last_trace = -math.inf
            self.last_fault_report = None
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='louti-replay-cloud')
            self.command_pub = self.create_publisher(Twist, '/louti/patrol/scan_cmd', 10)
            self.status_pub = self.create_publisher(String, '/louti/replay/status', 10)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, '/louti/session_id', self.on_session, latched)
            self.create_subscription(Odometry, '/louti/body_odom', self.on_pose, qos_profile_sensor_data)
            self.create_subscription(Bool, '/louti/patrol/execution_enabled', self.on_enable, 10)
            self.create_subscription(PointCloud2, '/louti/lio/cloud_world', self.on_cloud,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
            self.create_timer(.05, self.tick)
            self.get_logger().info(f'复走巡航上限 {core.max_speed:.2f} m/s；转弯和终点按需减速')
            self.get_logger().info(f'复走轨迹偏差容差 {core.corridor:.2f} m；转弯角度故障限制已取消，允许平台折返转弯')
            if collision_check_enabled:
                self.get_logger().info(
                    f'复走碰撞范围：机身半径 {physical_radius:.2f} m，额外余量 {core.radius-physical_radius:.2f} m；'
                    '地面边界点需周围实测平面支持才过滤；小点簇先零速确认')
            else:
                self.get_logger().warning('人工监护复走：点云碰撞停车已关闭；不判定路线无障碍。暂停、遥控接管及定位失效停车保留。')

        def ros_now(self):
            return self.get_clock().now().nanoseconds*1e-9

        def on_session(self, msg):
            self.session = msg.data
            if self.session != route['session_id'] and core.started:
                core.fault = 'LIO 会话已改变，旧实测回放路线已失效'

        def on_pose(self, msg):
            stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            if stamp <= self.pose_stamp:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
            if (msg.header.frame_id != 'louti_world' or not np.isfinite(values).all()
                    or abs(np.linalg.norm(values[3:])-1.) > .02 or not -.1 <= self.ros_now()-stamp <= timing.odom):
                self.pose = None
                return
            self.pose = values[:3].copy()
            self.yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            self.pose_stamp, self.pose_rx = stamp, time.monotonic()

        def on_enable(self, msg):
            self.enabled, self.enabled_rx = bool(msg.data), time.monotonic()

        def on_cloud(self, raw):
            try:
                stamp = cloud_header(raw)
                if stamp <= self.cloud_stamp:
                    return
                if not -.1 <= self.ros_now()-stamp <= timing.cloud:
                    raise ValueError('实时点云源时间已过期或超前')
                self.cloud_stamp, self.cloud_rx = stamp, time.monotonic()
                self.pending = (raw, stamp, self.cloud_rx)
            except ValueError as exc:
                self.cloud_error, self.pending = str(exc), None

        @staticmethod
        def process_cloud(pending, pose):
            raw, stamp, received = pending
            message = deserialize_message(raw, PointCloud2)
            return ObstacleCloud(cloud_xyz(message), pose, snapshot_id=stamp), stamp, received

        def tick(self):
            now, ros_now = time.monotonic(), self.ros_now()
            try:
                if self.future is not None and self.future.done():
                    try:
                        self.obstacles, self.processed_stamp, self.processed_rx = self.future.result()
                        self.processed_at, self.cloud_error = now, None
                    except Exception as exc:
                        self.obstacles, self.cloud_error = None, '点云障碍检查失败：'+str(exc)
                    self.future = None
                if self.future is None and self.pending is not None and self.pose is not None and now-self.last_submit >= .2:
                    self.future = self.worker.submit(self.process_cloud, self.pending, self.pose.copy())
                    self.pending, self.last_submit = None, now
                reason = None
                if self.session != route['session_id']:
                    reason = '等待匹配的当前 LIO 会话；旧路线不可使用'
                elif self.pose is None:
                    reason = '尚未收到有效实时机身定位'
                elif odometry_problem(ros_now-self.pose_stamp, now-self.pose_rx, timing.odom):
                    reason = odometry_problem(ros_now-self.pose_stamp, now-self.pose_rx, timing.odom)
                elif self.enabled and not 0 <= now-self.enabled_rx <= .25:
                    reason = '执行许可心跳已过期'
                elif (self.obstacles is None or self.cloud_error or not 0 <= now-self.cloud_rx <= timing.cloud
                      or not -.1 <= ros_now-self.cloud_stamp <= timing.cloud
                      or not 0 <= now-self.processed_rx <= timing.cloud
                      or not -.1 <= ros_now-self.processed_stamp <= timing.cloud
                      or not 0 <= now-self.processed_at <= timing.cloud):
                    reason = self.cloud_error or '实时障碍检查已过期'
                enabled = self.enabled and 0 <= now-self.enabled_rx <= .25
                result = core.tick(now, self.pose if self.pose is not None else [math.nan]*3,
                    self.yaw, self.obstacles, enabled=enabled, healthy=reason is None,
                    reason=reason or '输入状态无效')
                command = Twist()
                command.linear.x, command.linear.y, command.angular.z = result.command
                self.command_pub.publish(command)
                new_fault = core.fault is not None and core.fault != self.last_fault_report
                if now-self.last_status >= .1 or new_fault:
                    state = {'route_id': options.route_file.stem, 'session_id': route['session_id'],
                             'ready': result.ready, 'reason': result.reason, 'progress_m': result.progress_m,
                             'total_m': result.total_m, 'completed': result.completed,
                             'source_cloud_age_sec': ros_now-self.processed_stamp if self.processed_stamp else None,
                             'obstacle_margin_m': core.radius-physical_radius,
                             'collision_check_enabled': collision_check_enabled,
                             'source_odom_age_sec': ros_now-self.pose_stamp if self.pose_stamp else None,
                             'odom_timeout_sec': timing.odom, 'cloud_timeout_sec': timing.cloud,
                             'command': list(result.command), 'tracking': core.diagnostics}
                    self.status_pub.publish(String(data=json.dumps(state, ensure_ascii=False, allow_nan=False)))
                    self.last_status = now
                    if core.started and (now-self.last_trace >= 1. or new_fault):
                        self.get_logger().info('REPLAY_TRACE '+json.dumps(state, ensure_ascii=False, allow_nan=False))
                        self.last_trace = now
                    if new_fault:
                        self.last_fault_report = core.fault
                        self.get_logger().warning('REPLAY_STOP '+json.dumps(state, ensure_ascii=False, allow_nan=False))
                        if core.diagnostics.get('obstacle') and self.obstacles is not None:
                            # Save the already-stopped decision's exact bounded
                            # input. Never publish/replay motion from this file.
                            try:
                                folder = options.route_file.parent.parent/'obstacles'
                                folder.mkdir(parents=True, exist_ok=True)
                                path = folder/(options.route_file.stem+'.npz')
                                np.savez_compressed(path, points_world=self.obstacles.points,
                                    cloud_origin=self.obstacles.origin, route_points=core.points,
                                    snapshot_json=json.dumps(state, ensure_ascii=False, allow_nan=False))
                                self.get_logger().info('障碍证据已保存：'+str(path))
                            except OSError as exc:
                                self.get_logger().warning('障碍证据保存失败：'+str(exc))
            except Exception as exc:
                core.fault = '回放处理异常，已停止：'+str(exc)
                self.command_pub.publish(Twist())
                self.status_pub.publish(String(data=json.dumps({'route_id': options.route_file.stem,
                    'session_id': route['session_id'], 'ready': False, 'reason': core.fault,
                    'progress_m': core.progress, 'total_m': core.total, 'completed': False}, ensure_ascii=False)))

    node = ReplayFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.command_pub.publish(Twist())
        node.worker.shutdown(wait=False, cancel_futures=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
