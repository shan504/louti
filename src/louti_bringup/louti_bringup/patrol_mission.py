"""Saved-map patrol orchestration. Explicit UI start is the only arm trigger.

SCAN publishes to a private input. This node owns the final velocity and route
validity topics; the independently running Go2 SafetyGate remains authoritative.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from uuid import uuid4

import numpy as np
import yaml

from .configuration import robot_config
from .geometry import transform, matrix_quaternion
from .patrol_map import PatrolMap
from .patrol_mission_core import ACTIVE, Goal, Mission, angle, path_distance


def plan_saved_route(map_object, start, goals):
    """Pure worker task; ROS heartbeats continue while the saved graph is searched."""
    points, goal_indices = [np.asarray(start, dtype=float).copy()], []
    for goal in goals:
        leg = np.asarray(map_object.plan(points[-1], [goal.position]), dtype=float)
        if leg.ndim != 2 or leg.shape[1] != 3 or len(leg) == 0 or not np.isfinite(leg).all():
            raise ValueError('全局规划未产生有效三维路径')
        for point in leg:
            if np.linalg.norm(point-points[-1]) >= .001:
                points.append(point.copy())
        if np.linalg.norm(points[-1]-goal.position) > .03:
            raise ValueError('全局路径未到达目标地面')
        goal_indices.append(len(points)-1)
        if len(points) > 10000:
            raise ValueError('当前队列路径过长，请减少一次巡检的目标数量')
    return np.asarray(points), goal_indices


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, Point
    from nav_msgs.msg import Odometry, Path as RosPath
    from std_msgs.msg import Bool, String, ColorRGBA
    from std_srvs.srv import SetBool
    from visualization_msgs.msg import Marker, MarkerArray

    parser = argparse.ArgumentParser(description='Saved-map multi-floor patrol; startup never arms motors')
    parser.add_argument('--map', dest='map_dir', default='')
    parser.add_argument('--config', default='/project-config/local/robot.yaml')
    parser.add_argument('--runtime-dir', default='/runtime/patrol')
    options, ros_args = parser.parse_known_args(args)

    class PatrolNode(Node):
        def __init__(self):
            super().__init__('louti_patrol_mission')
            self.map = PatrolMap(self.declare_parameter('map_dir', options.map_dir).value)
            self.config_file = self.declare_parameter('config_file', options.config).value
            self.cfg = robot_config(self.config_file)
            self.runtime = Path(self.declare_parameter('runtime_dir', options.runtime_dir).value)
            self.queue_directory = self.runtime/'queues'/self.map.map_id
            self.queue_directory.mkdir(parents=True, exist_ok=True)
            self.mission = Mission(self.map.map_id, corridor=self.cfg['corridor_radius_m'],
                                   max_yaw=self.cfg['max_yaw'])
            self.session = None
            self.pose = self.alignment = None
            self.pose_rx = self.alignment_rx = -math.inf
            self.pose_stamp = 0.
            self.map_valid = self.body_valid = self.armed = False
            self.map_valid_rx = self.body_valid_rx = self.armed_rx = -math.inf
            self.map_status, self.gate_status = {}, {}
            self.map_status_rx = self.gate_status_rx = -math.inf
            self.scan_command, self.scan_rx = (0., 0., 0.), -math.inf
            self.scan_process = self.scan_log = None
            self.scan_stop_at = None
            self.route_map = None
            self.pending_start = None
            self.plan_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='patrol-route')
            self.plan_future = self.plan_context = None
            self.arm_future = None
            self.arm_attempted = False
            self.arm_accepted_at = None
            self.arm_deadline = None
            self.forward_after = math.inf
            self.last_tick = time.monotonic()
            self.last_progress_pose = None
            self.last_progress_at = self.last_tick
            self.last_status_at = -math.inf
            self.persist_after = -math.inf
            self.lock_generation = None
            self.last_disarm_request = -math.inf
            self.last_operator_error = ''
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.command_pub = self.create_publisher(Twist, '/louti/cmd_vel', 1)
            self.execution_pub = self.create_publisher(Bool, '/louti/patrol/execution_enabled', 1)
            self.route_valid_pub = self.create_publisher(Bool, '/louti/route_valid', 1)
            self.route_status_pub = self.create_publisher(String, '/louti/route_status', 1)
            self.active_pub = self.create_publisher(Bool, '/louti/patrol/mission_active', latched)
            self.status_pub = self.create_publisher(String, '/louti/patrol/status', latched)
            self.goals_pub = self.create_publisher(MarkerArray, '/louti/patrol/goals', latched)
            self.path_pub = self.create_publisher(RosPath, '/louti/patrol/route', latched)
            self.arm_client = self.create_client(SetBool, '/louti/arm')
            self.create_subscription(String, '/louti/session_id', self.on_session, latched)
            self.create_subscription(Odometry, '/louti/body_odom', self.on_pose, qos_profile_sensor_data)
            self.create_subscription(TransformStamped, '/louti/patrol/alignment', self.on_alignment, 1)
            self.create_subscription(Bool, '/louti/patrol/localization_valid', self.on_map_valid, 1)
            self.create_subscription(Bool, '/louti/localization_valid', self.on_body_valid, 1)
            self.create_subscription(String, '/louti/patrol/localization_status', self.on_map_status, 1)
            self.create_subscription(String, '/louti/gate_status', self.on_gate_status, 1)
            self.create_subscription(Bool, '/louti/armed', self.on_armed, 1)
            self.create_subscription(Twist, '/louti/patrol/scan_cmd', self.on_scan, 1)
            self.create_subscription(String, '/louti/patrol/goal_request', self.on_goal, 10)
            self.create_subscription(String, '/louti/patrol/action', self.on_action, 10)
            self.create_timer(.02, self.tick)
            self.publish_visuals()
            self.get_logger().info('已加载巡检地图；添加目标不会运动，必须明确点击 start。')

        def source_fresh(self, stamp, maximum=.3):
            value = stamp.sec+stamp.nanosec*1e-9
            age = self.get_clock().now().nanoseconds*1e-9-value
            return value > 0 and -.1 <= age <= maximum

        def on_session(self, msg):
            if msg.data != self.session:
                if self.session is not None and self.mission.active:
                    self.fail('LIO 会话发生变化，请重新定位后明确继续')
                self.pose = self.alignment = None
                self.pose_stamp = 0.
                self.pose_rx = self.alignment_rx = -math.inf
                self.body_valid = self.map_valid = False
                self.map_status = {}
                self.map_status_rx = -math.inf
            self.session = msg.data

        def on_pose(self, msg):
            if msg.header.frame_id != 'louti_world' or not self.source_fresh(msg.header.stamp):
                self.body_valid = False
                return
            stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            if stamp <= self.pose_stamp:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            try:
                self.pose = transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                self.pose_rx, self.pose_stamp = time.monotonic(), stamp
            except ValueError:
                self.body_valid = False

        def on_alignment(self, msg):
            if (msg.header.frame_id != 'louti_map' or msg.child_frame_id != 'louti_world'
                    or not self.source_fresh(msg.header.stamp, 1.)):
                self.map_valid = False
                return
            p, q = msg.transform.translation, msg.transform.rotation
            try:
                self.alignment = transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                self.alignment_rx = time.monotonic()
            except ValueError:
                self.map_valid = False

        def on_map_valid(self, msg):
            self.map_valid, self.map_valid_rx = bool(msg.data), time.monotonic()

        def on_body_valid(self, msg):
            self.body_valid, self.body_valid_rx = bool(msg.data), time.monotonic()

        def on_map_status(self, msg):
            try:
                self.map_status = json.loads(msg.data)
                self.map_status_rx = time.monotonic()
            except (TypeError, ValueError):
                self.map_valid = False

        def on_gate_status(self, msg):
            try:
                self.gate_status = json.loads(msg.data)
                self.gate_status_rx = time.monotonic()
            except (TypeError, ValueError):
                self.gate_status = {}

        def on_armed(self, msg):
            self.armed, self.armed_rx = bool(msg.data), time.monotonic()

        def on_scan(self, msg):
            values = [msg.linear.x, msg.linear.y, msg.angular.z]
            if (not all(math.isfinite(v) for v in values)
                    or any(abs(v) > 1e-9 for v in (msg.linear.z, msg.angular.x, msg.angular.y))
                    or abs(values[0]) > self.cfg['max_vx']+1e-6
                    or abs(values[1]) > self.cfg['max_vy']+1e-6
                    or abs(values[2]) > self.cfg['max_yaw']+1e-6):
                if self.mission.active:
                    self.fail('SCAN 输出无效或超出室内速度限制')
                return
            self.scan_command, self.scan_rx = tuple(values), time.monotonic()

        def healthy(self, now):
            status = self.map_status
            return (self.pose is not None and self.alignment is not None and self.session
                    and self.map_valid and self.body_valid
                    and 0 <= now-self.pose_rx <= .3
                    and -.1 <= self.get_clock().now().nanoseconds*1e-9-self.pose_stamp <= .3
                    and 0 <= now-self.alignment_rx <= .5
                    and 0 <= now-self.map_valid_rx <= .5 and 0 <= now-self.body_valid_rx <= .5
                    and 0 <= now-self.map_status_rx <= .5
                    and status.get('map_id') == self.map.map_id
                    and status.get('session_id') == self.session)

        def on_goal(self, msg):
            try:
                value = json.loads(msg.data)
                goal = Goal.parse(value)
                if value.get('map_id') != self.map.map_id:
                    raise ValueError('目标属于另一张地图')
                snapped = self.map.snap_goal(goal.floor_id, *goal.position[:2])
                if np.linalg.norm(np.asarray(snapped)-goal.position) > .04:
                    raise ValueError('目标高度或地面位置不匹配当前楼层')
                self.mission.add(value['map_id'], goal.as_dict())
                self.last_operator_error = ''
                self.persist()
                self.publish_visuals()
            except (ValueError, TypeError, KeyError) as exc:
                self.operator_error(exc)

        def operator_error(self, error):
            self.last_operator_error = str(error)
            self.get_logger().warning(str(error))

        def on_action(self, msg):
            try:
                action = msg.data.strip()
                if action.startswith('{'):
                    action = json.loads(action)['action']
                if action in ('start', 'resume'):
                    now = time.monotonic()
                    if self.mission.active or self.arm_future is not None:
                        raise ValueError('已有任务启动或执行中，请先暂停')
                    if self.armed or now-self.armed_rx > .5:
                        raise ValueError('运动门控未明确停止，请先暂停并等待门控状态')
                    if not self.healthy(now):
                        raise ValueError('当前地图定位尚未 ready，请先完成定位')
                    if not self.mission.goals:
                        raise ValueError('请先添加巡检目标')
                    self.pending_start = (action == 'resume', now)
                    self.mission.phase, self.mission.reason = 'preparing', '锁定地图定位并准备三维路线'
                    self.arm_attempted, self.arm_accepted_at = False, None
                    self.arm_deadline = now+15.
                    self.lock_generation = None
                    self.active_pub.publish(Bool(data=True))
                elif action in ('pause', 'cancel'):
                    self.mission.pause() if action == 'pause' else self.mission.cancel()
                    self.pending_start = None
                    self.cancel_planning()
                    self.request_disarm()
                    self.stop_scan()
                    self.persist()
                elif action == 'clear':
                    if self.armed:
                        raise ValueError('请先暂停运动')
                    self.mission.clear()
                    self.route_map = None
                    self.persist()
                    self.publish_visuals()
                elif action == 'undo':
                    self.mission.undo()
                    self.persist()
                    self.publish_visuals()
                elif action.startswith('save:'):
                    path = self.mission.save(self.queue_directory, action.split(':', 1)[1])
                    self.mission.reason = '巡检队列已保存：'+path.name
                elif action.startswith('load:'):
                    if self.armed or self.mission.active:
                        raise ValueError('请先暂停运动')
                    candidate = Mission(self.map.map_id, corridor=self.cfg['corridor_radius_m'],
                                        max_yaw=self.cfg['max_yaw'])
                    candidate.load(self.queue_directory, action.split(':', 1)[1])
                    for goal in candidate.goals:
                        if np.linalg.norm(self.map.snap_goal(goal.floor_id, *goal.position[:2])-goal.position) > .04:
                            raise ValueError('保存的点位不再匹配当前地图地面')
                    self.mission = candidate
                    self.route_map = None
                    self.publish_visuals()
                else:
                    raise ValueError('未知操作；使用 start/pause/resume/cancel/clear/undo/save:名称/load:名称')
                self.last_operator_error = ''
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.operator_error(exc)

        def prepare(self, now):
            resume, requested = self.pending_start
            if not self.healthy(now):
                raise ValueError('准备路线期间定位失效')
            if self.scan_process is not None and self.scan_process.poll() is None:
                return
            if not self.map_status.get('locked') or now-requested < .25:
                return
            index = self.mission.index if resume else 0
            if index >= len(self.mission.goals):
                raise ValueError('队列已完成；使用 start 重新执行')
            generation = self.map_status.get('alignment_generation', self.map_status.get('generation'))
            if self.plan_future is None:
                alignment = self.alignment.copy()
                start = (alignment @ self.pose)[:3, 3]
                self.plan_context = (self.session, alignment, generation)
                self.plan_future = self.plan_worker.submit(plan_saved_route, self.map, start,
                                                           tuple(self.mission.goals[index:]))
                return
            if not self.plan_future.done():
                return
            session, alignment, prepared_generation = self.plan_context
            if (session != self.session or generation != prepared_generation
                    or not np.allclose(alignment, self.alignment, atol=1e-6)):
                raise ValueError('规划过程中地图坐标变化，请重新定位后启动')
            route_map, goal_indices = self.plan_future.result()
            self.plan_future = self.plan_context = None
            inverse = np.linalg.inv(alignment)
            route_world = route_map @ inverse[:3, :3].T + inverse[:3, 3]
            # begin() disallows active missions; preparing is a lock-only stage.
            self.mission.phase = 'paused'
            self.mission.begin(self.session, alignment, route_world, resume=resume, goal_indices=goal_indices)
            self.route_map = route_map
            self.lock_generation = self.map_status.get('alignment_generation', self.map_status.get('generation'))
            self.pending_start = None
            self.arm_deadline = time.monotonic()+15.
            if len(route_world) > 1:
                directory = self.runtime/'sessions'
                directory.mkdir(parents=True, exist_ok=True)
                route_file = directory/(str(uuid4())+'.yaml')
                route_file.write_text(yaml.safe_dump({'schema': 1, 'frame': 'louti_world',
                    'session_id': self.session, 'map_id': self.map.map_id,
                    'body_waypoints': route_world.tolist()}))
                log_dir = self.runtime/'logs'
                log_dir.mkdir(parents=True, exist_ok=True)
                self.scan_log = (log_dir/(route_file.stem+'.log')).open('w')
                self.scan_rx = -math.inf
                self.scan_process = subprocess.Popen([
                    'ros2', 'launch', '/project-code/src/louti_bringup/launch/patrol_navigation.launch.py',
                    'route_file:='+str(route_file), 'config_file:='+self.config_file],
                    stdin=subprocess.DEVNULL, stdout=self.scan_log, stderr=subprocess.STDOUT,
                    start_new_session=True)
                self.scan_stop_at = None
            self.forward_after = math.inf
            self.publish_visuals()

        def ownership_valid(self):
            return (self.count_publishers('/louti/cmd_vel') == 1
                    and self.count_publishers('/louti/route_valid') == 1
                    and self.count_publishers('/louti/patrol/execution_enabled') == 1)

        def request_disarm(self):
            self.execution_pub.publish(Bool(data=False))
            self.command_pub.publish(Twist())
            self.route_valid_pub.publish(Bool(data=False))
            now = time.monotonic()
            if self.arm_client.service_is_ready() and now-self.last_disarm_request >= .1:
                self.arm_client.call_async(SetBool.Request(data=False))
                self.last_disarm_request = now
            self.forward_after = math.inf

        def fail(self, reason):
            self.mission.fault(reason)
            self.pending_start = None
            self.cancel_planning()
            self.request_disarm()
            self.stop_scan()
            self.persist()

        def cancel_planning(self):
            if self.plan_future is not None:
                self.plan_future.cancel()
            # A running worker may finish, but it has no references to mission
            # state and its discarded result can never launch or arm anything.
            self.plan_future = self.plan_context = None

        def stop_scan(self):
            if self.scan_process is not None and self.scan_process.poll() is None and self.scan_stop_at is None:
                os.killpg(self.scan_process.pid, signal.SIGINT)
                self.scan_stop_at = time.monotonic()

        def reap_scan(self, now):
            if self.scan_process is None:
                return
            code = self.scan_process.poll()
            if code is not None:
                unexpected = self.scan_stop_at is None and self.mission.phase in ('ready', 'running', 'aligning')
                self.scan_process, self.scan_stop_at = None, None
                if self.scan_log:
                    self.scan_log.close()
                    self.scan_log = None
                if unexpected:
                    self.fail(f'SCAN 进程退出（{code}），请检查 runtime/patrol/logs')
            elif self.scan_stop_at is not None:
                elapsed = now-self.scan_stop_at
                if elapsed > 6.:
                    os.killpg(self.scan_process.pid, signal.SIGKILL)
                elif elapsed > 3.:
                    os.killpg(self.scan_process.pid, signal.SIGTERM)

        def tick(self):
            now = time.monotonic()
            try:
                if self.mission.phase in ('running', 'aligning') and now-self.last_tick > .25:
                    self.fail('任务处理超时，运动已停止')
                self.last_tick = now
                self.reap_scan(now)
                # A cancelled request may still succeed at the remote service.
                # Collect it globally, stop again, and never activate its epoch.
                if self.arm_future is not None and self.arm_future.done() and self.mission.phase != 'ready':
                    self.arm_future = None
                    self.arm_accepted_at = None
                    self.request_disarm()
                if self.armed and self.mission.phase not in ('ready', 'running', 'aligning'):
                    self.request_disarm()
                if (self.armed and self.mission.phase == 'ready' and self.arm_future is None
                        and self.arm_accepted_at is None):
                    self.fail('运动门控被任务之外的来源启用，已停止')
                if self.pending_start is not None:
                    if now > self.arm_deadline:
                        self.fail('启动预检超时：'+str(self.gate_status.get('blocking', '定位锁定未完成')))
                    else:
                        self.prepare(now)
                route_valid, route_reason = False, self.mission.reason
                healthy = bool(self.healthy(now) and self.ownership_valid())
                if self.mission.phase in ('ready', 'running', 'aligning'):
                    route_valid, route_reason = self.mission.check_route(
                        self.pose[:3, 3] if self.pose is not None else [math.nan]*3,
                        self.session, self.alignment)
                    generation = self.map_status.get('alignment_generation', self.map_status.get('generation'))
                    route_valid = bool(route_valid and healthy and self.map_status.get('locked')
                                       and generation == self.lock_generation)
                    if not route_valid and self.mission.phase != 'ready':
                        self.fail(route_reason if not healthy else '地图定位锁定或版本失效')
                scan_required = self.mission.path is not None and len(self.mission.path) > 1
                scan_ready = (not scan_required or (self.scan_process is not None
                    and self.scan_process.poll() is None and now-self.scan_rx <= .2
                    and self.count_publishers('/louti/patrol/scan_cmd') == 1))
                if self.mission.phase == 'ready':
                    if not route_valid:
                        self.fail('启动前地图定位或路线已失效')
                    elif now > self.arm_deadline:
                        self.fail('运动门控预检超时：'+str(self.gate_status.get('blocking', '未知原因')))
                    elif self.arm_future is None and not self.arm_attempted and scan_ready:
                        if (now-self.gate_status_rx <= .5 and self.gate_status.get('ready_to_arm')
                                and not self.gate_status.get('blocking') and self.arm_client.service_is_ready()):
                            self.arm_attempted = True
                            self.arm_future = self.arm_client.call_async(SetBool.Request(data=True))
                    if self.arm_future is not None and self.arm_future.done():
                        result = self.arm_future.result()
                        self.arm_future = None
                        if result is None or not result.success:
                            self.fail('运动门控拒绝启动：'+(result.message if result else '无响应'))
                        else:
                            self.arm_accepted_at = now
                    if self.arm_accepted_at is not None:
                        if self.armed and now-self.armed_rx <= .3:
                            self.mission.activate()
                            self.forward_after = now
                            self.last_progress_pose, self.last_progress_at = self.pose.copy(), now
                        elif now-self.arm_accepted_at > 1.:
                            self.fail('未收到运动门控使能确认')
                command, enabled, disarm = (0., 0., 0.), False, False
                previous_phase, previous_index = self.mission.phase, self.mission.index
                if self.mission.phase in ('running', 'aligning'):
                    armed = self.armed and now-self.armed_rx <= .3
                    scan_command = self.scan_command if self.scan_rx > self.forward_after else (0., 0., 0.)
                    yaw = math.atan2(self.pose[1, 0], self.pose[0, 0])
                    command, enabled, disarm = self.mission.tick(now, self.pose[:3, 3], yaw, scan_command,
                        armed=armed, healthy=healthy and scan_ready and bool(self.map_status.get('locked'))
                        and self.map_status.get('alignment_generation', self.map_status.get('generation')) == self.lock_generation,
                        session=self.session, alignment=self.alignment)
                    if previous_phase == 'aligning' and self.mission.phase == 'running':
                        self.forward_after = now
                    if self.last_progress_pose is not None:
                        displacement = np.linalg.norm(self.pose[:3, 3]-self.last_progress_pose[:3, 3])
                        yaw_change = abs(angle(yaw-math.atan2(self.last_progress_pose[1, 0], self.last_progress_pose[0, 0])))
                        if displacement > .03 or yaw_change > .05 or self.mission.index != previous_index:
                            self.last_progress_pose, self.last_progress_at = self.pose.copy(), now
                        elif now-self.last_progress_at > 30.:
                            self.fail('30 秒没有有效前进或转向，已暂停，请检查路线与障碍')
                            command, enabled, disarm = (0., 0., 0.), False, True
                if disarm:
                    self.request_disarm()
                    self.stop_scan()
                    self.persist()
                if self.mission.phase not in ('ready', 'running', 'aligning'):
                    route_valid = False
                if self.mission.phase not in ('running', 'aligning'):
                    command, enabled = (0., 0., 0.), False
                self.execution_pub.publish(Bool(data=bool(enabled)))
                self.route_valid_pub.publish(Bool(data=bool(route_valid)))
                self.route_status_pub.publish(String(data='ready' if route_valid else route_reason))
                self.active_pub.publish(Bool(data=self.mission.active))
                msg = Twist()
                msg.linear.x, msg.linear.y, msg.angular.z = command
                self.command_pub.publish(msg)
                if self.mission.index != previous_index:
                    self.persist()
                    self.publish_visuals()
                if now-self.last_status_at >= .2:
                    self.publish_status()
                    self.last_status_at = now
            except Exception as exc:
                self.get_logger().error('巡检已停止：'+str(exc))
                self.fail('巡检处理错误：'+str(exc))
                self.publish_status()

        def persist(self):
            try:
                self.mission.save(self.queue_directory, 'last_session')
            except OSError as exc:
                self.get_logger().warning('队列进度保存失败：'+str(exc))

        def publish_status(self):
            state = self.mission.snapshot()
            state.update(localization_valid=bool(self.healthy(time.monotonic())),
                         armed=bool(self.armed), operator_error=self.last_operator_error,
                         selected_map=self.map.map_id,
                         ready_to_arm=bool(self.gate_status.get('ready_to_arm', False)))
            self.status_pub.publish(String(data=json.dumps(state, ensure_ascii=False)))

        def publish_visuals(self):
            stamp = self.get_clock().now().to_msg()
            markers = MarkerArray()
            clear = Marker()
            clear.header.frame_id, clear.header.stamp = 'louti_map', stamp
            clear.action = Marker.DELETEALL
            markers.markers.append(clear)
            for index, goal in enumerate(self.mission.goals):
                marker = Marker()
                marker.header.frame_id, marker.header.stamp = 'louti_map', stamp
                marker.ns, marker.id, marker.type, marker.action = 'patrol_goals', index, Marker.ARROW, Marker.ADD
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = goal.position
                marker.pose.orientation.z, marker.pose.orientation.w = math.sin(goal.yaw/2), math.cos(goal.yaw/2)
                marker.scale.x, marker.scale.y, marker.scale.z = .35, .07, .07
                marker.color = ColorRGBA(r=.2 if index < self.mission.index else 1., g=.8, b=.2, a=1.)
                markers.markers.append(marker)
            self.goals_pub.publish(markers)
            path = RosPath()
            path.header.frame_id, path.header.stamp = 'louti_map', stamp
            if self.route_map is not None:
                for point in self.route_map:
                    pose = PoseStamped()
                    pose.header = path.header
                    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, point)
                    pose.pose.orientation.w = 1.
                    path.poses.append(pose)
            self.path_pub.publish(path)

        def close(self):
            self.mission.pause('巡检进程正在退出')
            try:
                if rclpy.ok():
                    self.request_disarm()
                    self.active_pub.publish(Bool(data=False))
            finally:
                self.cancel_planning()
                self.plan_worker.shutdown(wait=False, cancel_futures=True)
                self.stop_scan()
                if self.scan_process is not None:
                    try:
                        self.scan_process.wait(timeout=3.)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.scan_process.pid, signal.SIGKILL)
                        self.scan_process.wait(timeout=2.)
                self.persist()

    rclpy.init(args=ros_args)
    node = PatrolNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.close()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
