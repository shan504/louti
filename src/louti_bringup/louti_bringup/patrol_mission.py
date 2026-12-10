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

from .configuration import robot_config, motion_profile, replay_collision_checks
from .sensor_timing import sensor_timing, odometry_problem
from .geometry import transform, matrix_quaternion
from .patrol_map import PatrolMap
from .patrol_mission_core import ACTIVE, CommandFeedback, Goal, Mission, angle, path_distance
from .taught_route import load_replay_route
from .safety import gate_heartbeat_problem


def prepare_saved_replay(replay, start_map, corridor):
    """Keep survey order exactly; a near path crossing is not a replay start."""
    start = np.asarray(start_map, dtype=float)
    limit = min(float(corridor), .30)
    if start.shape != (3,) or not np.isfinite(start).all() or not .05 <= limit <= .30:
        raise ValueError('连续轨迹起点或路线走廊参数无效')
    distance = float(np.linalg.norm(start-replay.points[0]))
    if distance > limit:
        raise ValueError(f'机器狗距离原建图起点 {distance:.3f} 米，需在 {limit:.3f} 米内；'
                         '请遥控回建图起点并确认定位，然后重新点击开始')
    return replay.points.copy(), [len(replay.points)-1]


def plan_saved_route(map_object, start, goals, goal_offset=0):
    """Pure worker task; ROS heartbeats continue while the saved graph is searched."""
    points, goal_indices = [np.asarray(start, dtype=float).copy()], []
    for leg_index, goal in enumerate(goals):
        leg_start = points[-1].copy()
        try:
            leg = np.asarray(map_object.plan(leg_start, [goal.position]), dtype=float)
        except ValueError as exc:
            def coordinate(value):
                return '('+', '.join(f'{float(part):.3f}' for part in value)+')'
            origin = '机器人起点' if leg_index == 0 else '上一目标点'
            raise ValueError(
                f'第 {goal_offset+leg_index+1} 个目标规划失败：{origin} '
                f'{coordinate(leg_start)} → {goal.floor_id} 目标 '
                f'{coordinate(goal.position)}（louti_map，米）；{exc}') from exc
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
    parser.add_argument('--execution-mode', choices=('patrol', 'replay'), default='patrol')
    options, ros_args = parser.parse_known_args(args)

    class PatrolNode(Node):
        def __init__(self):
            super().__init__('louti_patrol_mission')
            self.map = PatrolMap(self.declare_parameter('map_dir', options.map_dir).value)
            self.config_file = self.declare_parameter('config_file', options.config).value
            self.execution_mode = options.execution_mode
            self.collision_check_enabled = replay_collision_checks(
                os.environ.get('LOUTI_REPLAY_COLLISION_MODE', 'checked'), self.execution_mode)
            self.cfg = motion_profile(robot_config(self.config_file), self.execution_mode)
            self.timing = sensor_timing(self.execution_mode)
            self.runtime = Path(self.declare_parameter('runtime_dir', options.runtime_dir).value)
            self.queue_directory = self.runtime/'queues'/self.map.map_id
            self.queue_directory.mkdir(parents=True, exist_ok=True)
            self.mission = Mission(self.map.map_id, corridor=self.cfg['corridor_radius_m'],
                                   max_yaw=self.cfg['max_yaw'], continuous=self.execution_mode == 'replay')
            taught_name = os.environ.get('LOUTI_REPLAY_ROUTE', '')
            taught_path = self.runtime/'taught'/(taught_name+'.json') if taught_name else None
            self.replay = load_replay_route(self.map, taught_path, forward_stairs=True) if self.execution_mode == 'replay' else None
            if self.replay is not None:
                final = self.replay.points[-1]
                floor = min(self.map.floors, key=lambda value: abs(value['body_z']-final[2]))
                self.mission.add(self.map.map_id, dict(floor_id=floor['id'], position=final.tolist(),
                                                     yaw=self.replay.final_yaw))
                self.mission.reason = (f'已加载 {self.replay.length_m:.1f} 米连续复走路线；'
                    f'已合并 {self.replay.small_backtracks_removed} 处局部短折返；确认位于原起点后点击开始')
                if taught_name:
                    self.mission.reason = f'新轨迹 {taught_name}｜'+self.mission.reason
                if self.replay.stair_slip_repairs:
                    self.get_logger().info('STAIR_SLIP_PREPARE '+json.dumps(
                        self.replay.stair_slip_repairs, ensure_ascii=False))
            self.session = None
            self.pose = self.alignment = None
            self.pose_rx = self.alignment_rx = -math.inf
            self.pose_stamp = 0.
            self.map_valid = self.body_valid = self.armed = False
            self.map_valid_rx = self.body_valid_rx = self.armed_rx = -math.inf
            self.map_status, self.gate_status = {}, {}
            self.map_status_rx = self.gate_status_rx = -math.inf
            self.body_status, self.body_status_rx = '', -math.inf
            self.scan_command, self.scan_rx = (0., 0., 0.), -math.inf
            self.scan_process = self.scan_log = None
            self.scan_stop_at = None
            self.route_map = self.replay.points.copy() if self.replay is not None else None
            self.replay_status, self.replay_status_rx, self.replay_route_id = {}, -math.inf, None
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
            self.last_progress_warning_at = -math.inf
            self.progress_warning = ''
            self.last_status_at = -math.inf
            self.persist_after = -math.inf
            self.lock_generation = None
            self.last_disarm_request = -math.inf
            self.last_operator_error = ''
            self.feedback = CommandFeedback()
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.command_pub = self.create_publisher(Twist, '/louti/cmd_vel', 1)
            self.execution_pub = self.create_publisher(Bool, '/louti/patrol/execution_enabled', 1)
            self.route_valid_pub = self.create_publisher(Bool, '/louti/route_valid', 1)
            self.route_status_pub = self.create_publisher(String, '/louti/route_status', 1)
            self.active_pub = self.create_publisher(Bool, '/louti/patrol/mission_active', latched)
            self.status_pub = self.create_publisher(String, '/louti/patrol/status', latched)
            self.ack_pub = self.create_publisher(String, '/louti/patrol/ack', latched)
            self.goals_pub = self.create_publisher(MarkerArray, '/louti/patrol/goals', latched)
            self.path_pub = self.create_publisher(RosPath, '/louti/patrol/route', latched)
            self.arm_client = self.create_client(SetBool, '/louti/arm')
            self.create_subscription(String, '/louti/session_id', self.on_session, latched)
            self.create_subscription(Odometry, '/louti/body_odom', self.on_pose, qos_profile_sensor_data)
            self.create_subscription(TransformStamped, '/louti/patrol/alignment', self.on_alignment, 1)
            self.create_subscription(Bool, '/louti/patrol/localization_valid', self.on_map_valid, 1)
            self.create_subscription(Bool, '/louti/localization_valid', self.on_body_valid, 1)
            self.create_subscription(String, '/louti/localization_status', self.on_body_status, 1)
            self.create_subscription(String, '/louti/patrol/localization_status', self.on_map_status, 1)
            self.create_subscription(String, '/louti/gate_status', self.on_gate_status, 1)
            self.create_subscription(String, '/louti/replay/status', self.on_replay_status, 1)
            self.create_subscription(Bool, '/louti/armed', self.on_armed, 1)
            self.create_subscription(Twist, '/louti/patrol/scan_cmd', self.on_scan, 1)
            self.create_subscription(String, '/louti/patrol/goal_request', self.on_goal, 10)
            self.create_subscription(String, '/louti/patrol/action', self.on_action, 10)
            self.create_timer(.02, self.tick)
            self.publish_visuals()
            self.get_logger().info(self.mission.reason if self.replay is not None else
                                   '已加载巡检地图；添加目标不会运动，必须明确点击 start。')

        def source_fresh(self, stamp, maximum=None):
            maximum = self.timing.odom if maximum is None else maximum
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
                self.body_status, self.body_status_rx = '', -math.inf
                self.replay_status, self.replay_status_rx = {}, -math.inf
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

        def on_body_status(self, msg):
            self.body_status, self.body_status_rx = str(msg.data).strip(), time.monotonic()

        def on_map_status(self, msg):
            try:
                value = json.loads(msg.data)
                if not isinstance(value, dict):
                    raise ValueError('Map localization status must be an object')
                self.map_status = value
                self.map_status_rx = time.monotonic()
            except (TypeError, ValueError):
                self.map_valid = False

        def on_gate_status(self, msg):
            try:
                value = json.loads(msg.data)
                if not isinstance(value, dict):
                    raise ValueError('Gate status must be an object')
                self.gate_status = value
                self.gate_status_rx = time.monotonic()
            except (TypeError, ValueError):
                self.gate_status = {}

        def on_replay_status(self, msg):
            try:
                value = json.loads(msg.data)
                if not isinstance(value, dict):
                    raise ValueError('Replay status must be an object')
                self.replay_status, self.replay_status_rx = value, time.monotonic()
            except (TypeError, ValueError):
                self.replay_status, self.replay_status_rx = {}, -math.inf

        def replay_ready(self, now):
            if self.execution_mode != 'replay':
                return True, ''
            status = self.replay_status
            if not 0 <= now-self.replay_status_rx <= .5:
                return False, '尚无最新连续轨迹跟随状态'
            if (not self.replay_route_id or status.get('route_id') != self.replay_route_id
                    or status.get('session_id') != self.session):
                return False, '连续轨迹跟随器与本次路线或建图会话不一致'
            return status.get('ready') is True, str(status.get('reason', '连续轨迹跟随器尚未就绪'))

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
                    and 0 <= now-self.pose_rx <= self.timing.odom
                    and -.1 <= self.get_clock().now().nanoseconds*1e-9-self.pose_stamp <= self.timing.odom
                    and 0 <= now-self.alignment_rx <= .5
                    and 0 <= now-self.map_valid_rx <= .5 and 0 <= now-self.body_valid_rx <= .5
                    and 0 <= now-self.map_status_rx <= .5
                    and status.get('map_id') == self.map.map_id
                    and status.get('session_id') == self.session)

        def health_reason(self, now):
            if self.pose is None or not self.session:
                return '尚未收到当前会话机身位姿'
            problem = odometry_problem(self.get_clock().now().nanoseconds*1e-9-self.pose_stamp,
                                       now-self.pose_rx, self.timing.odom)
            if problem:
                return problem
            if not self.body_valid or not 0 <= now-self.body_valid_rx <= .5:
                detail = self.body_status if 0 <= now-self.body_status_rx <= .5 else ''
                return '实时里程计无效：'+(detail if detail and detail != 'ready' else '等待上游有效位姿确认')
            if not self.map_valid or not 0 <= now-self.map_valid_rx <= .5:
                detail = str(self.map_status.get('reason', ''))
                return '地图定位未通过当前确认：'+(detail if detail != 'ready' else '等待有效状态')
            if not 0 <= now-self.map_status_rx <= .5:
                return '地图定位状态心跳中断'
            if (self.map_status.get('map_id') != self.map.map_id or
                    self.map_status.get('session_id') != self.session):
                return '地图定位会话或地图标识不匹配'
            if self.alignment is None or not 0 <= now-self.alignment_rx <= .5:
                return '地图坐标变换心跳中断'
            return '定位输入状态未通过；等待一致的有效状态'

        def on_goal(self, msg):
            try:
                if getattr(self, 'execution_mode', 'patrol') == 'replay':
                    raise ValueError('当前是连续建图轨迹回放，无需添加中间目标；请确认原起点后点击开始')
                value = json.loads(msg.data)
                goal = Goal.parse(value)
                if value.get('map_id') != self.map.map_id:
                    raise ValueError('目标属于另一张地图')
                snapped = self.map.snap_goal(goal.floor_id, *goal.position[:2])
                if np.linalg.norm(np.asarray(snapped)-goal.position) > .04:
                    raise ValueError('目标高度或地面位置不匹配当前楼层')
                self.mission.add(value['map_id'], goal.as_dict())
                self.persist()
                self.publish_visuals()
                number = len(self.mission.goals)
                self.acknowledge('goal', True,
                    f'已添加第 {number} 个目标（{goal.floor_id}），当前共 {number} 点；添加目标不会运动',
                    goal_number=number, floor_id=goal.floor_id, position=list(goal.position), yaw=goal.yaw)
            except (ValueError, TypeError, KeyError) as exc:
                self.operator_error(exc, command='goal')

        def acknowledge(self, command, accepted, message, **details):
            result = self.feedback.record(command, accepted, message, **details)
            self.last_operator_error = self.feedback.error
            self.ack_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
            self.publish_status()

        def operator_error(self, error, command='action'):
            self.get_logger().warning(str(error))
            self.acknowledge(command, False, str(error))

        def start_blockers(self, now):
            blockers = []
            upstream_reason = self.body_status if 0 <= now-self.body_status_rx <= .5 else ''
            if self.mission.active or self.arm_future is not None:
                blockers.append('已有任务正在启动或运行，请先暂停')
            if not self.mission.goals:
                blockers.append('尚未收到有效目标；请在右侧选择楼层后点位，并确认出现编号')
            if self.armed or not 0 <= now-self.armed_rx <= .5:
                blockers.append('运动门控尚未确认停止或状态未更新，请先暂停并等待状态恢复')
            if not self.session or self.pose is None:
                blockers.append('尚未收到当前会话机身位姿；上游里程计状态：'+upstream_reason if upstream_reason else
                    '尚未收到当前建图会话的机器狗位姿，请等待雷达定位初始化')
            elif not self.body_valid or not 0 <= now-self.body_valid_rx <= .5:
                blockers.append('实时机身位姿不可用；上游里程计状态：'+upstream_reason if upstream_reason else
                    '实时雷达里程计尚未就绪，请保持机器狗静止等待初始化')
            elif (not 0 <= now-self.pose_rx <= self.timing.odom
                    or not -.1 <= self.get_clock().now().nanoseconds*1e-9-self.pose_stamp <= self.timing.odom):
                blockers.append('实时位姿数据已过期，当前不能启动运动')
            status = self.map_status
            if not 0 <= now-self.map_status_rx <= .5:
                blockers.append('没有收到最新的地图定位状态，请检查巡检定位进程')
            elif status.get('map_id') != self.map.map_id or status.get('session_id') != self.session:
                blockers.append('地图定位与当前地图或建图会话不一致，需要重新设置初始位姿')
            elif not self.map_valid or not 0 <= now-self.map_valid_rx <= .5:
                detail = str(status.get('seed_error') or status.get('reason') or '').strip()
                if status.get('seed_error') or status.get('seed_status') == 'rejected':
                    blockers.append('地图初始位姿未通过：' + (detail or '请查看最新定位状态'))
                elif not status.get('seed_floor') and status.get('initial_pose_mode') == 'saved-start':
                    blockers.append('保存起点定位暂不可用，请先恢复实时机身位姿' if
                        upstream_reason and (self.pose is None or not self.body_valid) else
                        '等待实时机身位姿，随后自动采用保存起点定位')
                elif not status.get('seed_floor'):
                    blockers.append('尚未设置地图初始位姿：先选机器狗所在楼层，用定位工具点当前位置并拖出朝向')
                else:
                    blockers.append('地图匹配尚未通过：' + detail if detail else
                        '地图匹配尚未通过；请检查初始位置和朝向，等待定位状态变为有效')
            elif self.alignment is None or not 0 <= now-self.alignment_rx <= .5:
                blockers.append('地图坐标变换尚未就绪，请等待定位完成')
            if not self.ownership_valid():
                blockers.append('巡检控制话题存在冲突或尚未完成发现，不能启动运动')
            return blockers

        def on_action(self, msg):
            action = 'action'
            try:
                action = msg.data.strip()
                if action.startswith('{'):
                    action = json.loads(action)['action']
                if not isinstance(action, str):
                    raise ValueError('操作必须是 start、pause 等字符串')
                if getattr(self, 'execution_mode', 'patrol') == 'replay':
                    if action == 'resume':
                        raise ValueError('连续回放暂不支持中途恢复；请遥控回原建图起点，确认定位后点击开始')
                    if action.split(':', 1)[0] in ('clear', 'undo', 'load', 'save'):
                        raise ValueError('连续回放使用完整已保存建图轨迹，不修改或加载多点队列；请使用开始、暂停或取消')
                if action in ('start', 'resume'):
                    now = time.monotonic()
                    blockers = self.start_blockers(now)
                    if blockers:
                        raise ValueError('未启动：'+'；'.join(blockers))
                    if not self.healthy(now):
                        raise ValueError('未启动：当前地图定位数据不完整，请先完成定位')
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
                    if getattr(self, 'execution_mode', 'patrol') == 'replay':
                        self.mission.reason = '连续回放已停止；中途恢复不可用，请回原建图起点后重新开始'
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
                messages = {
                    'start': '已收到开始指令，正在锁定定位并规划；预检通过后才会启用运动',
                    'resume': '已收到继续指令，将从当前位姿规划剩余目标；预检通过后才会启用运动',
                    'pause': '已收到暂停指令，停止请求已发送；继续需明确点击继续',
                    'cancel': '已取消任务并发送停止请求，目标队列保留',
                    'clear': '目标队列已清空',
                    'undo': f'已撤销末尾目标，当前共 {len(self.mission.goals)} 点',
                }
                self.acknowledge(action, True, messages.get(action, self.mission.reason))
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.operator_error(exc, command=str(action)[:128])

        def prepare(self, now):
            resume, requested = self.pending_start
            if not self.healthy(now):
                # Still disarmed: preserve this explicit start request only
                # within its original preflight deadline, never during motion.
                self.mission.reason = '启动前等待：'+self.health_reason(now)
                return
            if self.scan_process is not None and self.scan_process.poll() is None:
                return
            if not self.map_status.get('locked') or now-requested < .25:
                return
            index = self.mission.index if resume else 0
            if index >= len(self.mission.goals):
                raise ValueError('队列已完成；使用 start 重新执行')
            generation = self.map_status.get('alignment_generation', self.map_status.get('generation'))
            if self.execution_mode == 'replay':
                if resume:
                    raise ValueError('连续回放不能从中途重新定位进度，请回原建图起点后点击开始')
                alignment = self.alignment.copy()
                start = (alignment @ self.pose)[:3, 3]
                route_map, goal_indices = prepare_saved_replay(self.replay, start, self.cfg['corridor_radius_m'])
            else:
                if self.plan_future is None:
                    alignment = self.alignment.copy()
                    start = (alignment @ self.pose)[:3, 3]
                    self.plan_context = (self.session, alignment, generation)
                    self.plan_future = self.plan_worker.submit(plan_saved_route, self.map, start,
                                                               tuple(self.mission.goals[index:]), index)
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
                    'collision_check_enabled': self.collision_check_enabled,
                    'stair_slip_repairs': (list(self.replay.stair_slip_repairs)
                                          if self.replay is not None else []),
                    'footprint_radius_m': self.map.footprint_radius_m,
                    'obstacle_inflation_m': (0. if self.execution_mode == 'replay'
                                             else self.map.obstacle_inflation_m),
                    'body_waypoints': route_world.tolist()}))
                log_dir = self.runtime/'logs'
                log_dir.mkdir(parents=True, exist_ok=True)
                self.scan_log = (log_dir/(route_file.stem+'.log')).open('w')
                self.scan_rx = -math.inf
                self.replay_route_id = route_file.stem if self.execution_mode == 'replay' else None
                self.replay_status, self.replay_status_rx = {}, -math.inf
                process_command = (['python3', '-m', 'louti_bringup.replay_follower',
                    '--route-file', str(route_file), '--config', self.config_file]
                    if self.execution_mode == 'replay' else [
                    'ros2', 'launch', '/project-code/src/louti_bringup/launch/patrol_navigation.launch.py',
                    'route_file:='+str(route_file), 'config_file:='+self.config_file])
                self.scan_process = subprocess.Popen(process_command,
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
                    engine = '连续轨迹跟随' if self.execution_mode == 'replay' else 'SCAN'
                    self.fail(f'{engine}进程退出（{code}），请检查 runtime/patrol/logs')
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
                ownership = self.ownership_valid()
                healthy = bool(self.healthy(now) and ownership)
                if self.mission.phase in ('ready', 'running', 'aligning'):
                    route_valid, route_reason = self.mission.check_route(
                        self.pose[:3, 3] if self.pose is not None else [math.nan]*3,
                        self.session, self.alignment)
                    generation = self.map_status.get('alignment_generation', self.map_status.get('generation'))
                    route_geometry_valid = route_valid
                    lock_valid = bool(self.map_status.get('locked') and generation == self.lock_generation)
                    if route_geometry_valid:
                        if not ownership:
                            route_reason = '巡检控制话题发布者冲突'
                        elif not healthy:
                            route_reason = self.health_reason(now)
                        elif not lock_valid:
                            route_reason = '地图定位锁定或版本失效'
                    route_valid = bool(route_geometry_valid and healthy and lock_valid)
                    if not route_valid and self.mission.phase != 'ready':
                        self.fail(route_reason)
                scan_required = self.mission.path is not None and len(self.mission.path) > 1
                scan_ready = (not scan_required or (self.scan_process is not None
                    and self.scan_process.poll() is None and now-self.scan_rx <= .2
                    and self.count_publishers('/louti/patrol/scan_cmd') == 1))
                replay_ready, replay_reason = self.replay_ready(now)
                scan_ready = scan_ready and replay_ready
                if self.execution_mode == 'replay' and self.mission.phase in ('running', 'aligning') and not replay_ready:
                    self.fail('连续轨迹跟随停止：'+replay_reason)
                if self.mission.phase == 'ready':
                    if now > self.arm_deadline:
                        self.fail(('启动预检超时：'+route_reason) if not route_valid else
                                  ('连续轨迹跟随预检超时：'+replay_reason) if not replay_ready else
                                  '运动门控预检超时：'+str(self.gate_status.get('blocking', '未知原因')))
                    elif not route_valid:
                        if route_geometry_valid and lock_valid and ownership and not self.arm_attempted:
                            self.mission.reason = '启动前等待：'+route_reason
                        else:
                            self.fail('启动前检查未通过：'+route_reason)
                    elif self.execution_mode == 'replay' and not replay_ready and self.arm_attempted:
                        self.fail('启用运动前连续轨迹跟随失效：'+replay_reason)
                    elif self.arm_future is None and not self.arm_attempted and scan_ready:
                        if (now-self.gate_status_rx <= .5 and self.gate_status.get('ready_to_arm')
                                and not self.gate_status.get('blocking') and self.arm_client.service_is_ready()):
                            self.arm_attempted = True
                            self.arm_future = self.arm_client.call_async(SetBool.Request(data=True))
                    if self.mission.phase == 'ready' and self.arm_future is not None and self.arm_future.done():
                        result = self.arm_future.result()
                        self.arm_future = None
                        if result is None or not result.success:
                            self.fail('运动门控拒绝启动：'+(result.message if result else '无响应'))
                        else:
                            self.arm_accepted_at = now
                    if self.mission.phase == 'ready' and self.arm_accepted_at is not None:
                        if not gate_heartbeat_problem(self.armed, self.armed_rx, now):
                            self.mission.activate()
                            self.forward_after = now
                            self.last_progress_pose, self.last_progress_at = self.pose.copy(), now
                            self.progress_warning, self.last_progress_warning_at = '', -math.inf
                        elif now-self.arm_accepted_at > 1.:
                            self.fail('未收到运动门控使能确认')
                command, enabled, disarm = (0., 0., 0.), False, False
                previous_phase, previous_index = self.mission.phase, self.mission.index
                if self.mission.phase in ('running', 'aligning'):
                    gate_problem = gate_heartbeat_problem(self.armed, self.armed_rx, now,
                                                          self.gate_status, self.gate_status_rx)
                    armed = not gate_problem
                    if gate_problem and healthy and scan_ready:
                        self.get_logger().warning('MISSION_GATE_STOP '+json.dumps({
                            'reason': gate_problem, 'armed': self.armed,
                            'armed_receipt_age_sec': now-self.armed_rx,
                            'gate_status_receipt_age_sec': now-self.gate_status_rx,
                            'gate_status': self.gate_status}, ensure_ascii=False))
                        self.fail(gate_problem)
                    scan_command = self.scan_command if self.scan_rx > self.forward_after else (0., 0., 0.)
                    yaw = math.atan2(self.pose[1, 0], self.pose[0, 0])
                    command, enabled, disarm = self.mission.tick(now, self.pose[:3, 3], yaw, scan_command,
                        armed=armed, healthy=healthy and scan_ready and bool(self.map_status.get('locked'))
                        and self.map_status.get('alignment_generation', self.map_status.get('generation')) == self.lock_generation,
                        session=self.session, alignment=self.alignment,
                        continuous_completed=self.execution_mode == 'replay' and
                            replay_ready and self.replay_status.get('completed') is True)
                    if previous_phase == 'aligning' and self.mission.phase == 'running':
                        self.forward_after = now
                    if self.observe_progress(now, yaw, previous_index):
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

        def observe_progress(self, now, yaw, previous_index):
            """Replay stagnation is diagnostic only, never a mission deadline."""
            if self.mission.phase not in ('running', 'aligning') or self.last_progress_pose is None:
                return False
            displacement = np.linalg.norm(self.pose[:3, 3]-self.last_progress_pose[:3, 3])
            yaw_change = abs(angle(yaw-math.atan2(self.last_progress_pose[1, 0], self.last_progress_pose[0, 0])))
            if displacement > .03 or yaw_change > .05 or self.mission.index != previous_index:
                self.last_progress_pose, self.last_progress_at = self.pose.copy(), now
                self.progress_warning, self.last_progress_warning_at = '', -math.inf
                return False
            elapsed = now-self.last_progress_at
            if self.execution_mode == 'replay':
                if elapsed >= 10. and now-self.last_progress_warning_at >= 10.:
                    self.progress_warning = (f'连续 {elapsed:.0f} 秒未观察到有效前进或转向；'
                        '复走无进展时长只提示，不触发自动停止')
                    self.get_logger().warning(self.progress_warning+'；速度下发/底盘回执：'+json.dumps({
                        'api_sent': self.gate_status.get('api_sent_command'),
                        'api_age': self.gate_status.get('api_sent_age_sec'),
                        'sport_api': self.gate_status.get('api_response_id'),
                        'sport_code': self.gate_status.get('api_response_code'),
                        'measured_speed_mps': self.gate_status.get('measured_speed_mps')}, ensure_ascii=False))
                    self.last_progress_warning_at = now
                return False
            if elapsed > 30.:
                self.fail('30 秒没有有效前进或转向，已暂停，请检查路线与障碍')
                return True
            return False

        def persist(self):
            try:
                self.mission.save(self.queue_directory,
                    'replay_last_session' if self.execution_mode == 'replay' else 'last_session')
            except OSError as exc:
                self.get_logger().warning('队列进度保存失败：'+str(exc))

        def publish_status(self):
            now = time.monotonic()
            blockers = self.start_blockers(now)
            state = self.mission.snapshot()
            phases = {'idle': '等待开始', 'preparing': '正在规划', 'ready': '正在预检',
                      'running': '正在巡检', 'aligning': '正在对齐朝向', 'paused': '已暂停',
                      'fault': '故障停止', 'completed': '巡检完成'}
            label = phases.get(self.mission.phase, self.mission.phase)
            can_start = not blockers and bool(self.healthy(now))
            # Rejected clicks remain in the acknowledgement history. They
            # must not override live readiness after localization recovers.
            primary = (self.mission.reason if self.mission.active or self.mission.phase == 'fault' else
                       '；'.join(blockers[:2]) if blockers else
                       '预检就绪，等待明确的开始操作' if can_start else
                       self.mission.reason)
            state.update(localization_valid=bool(self.healthy(now)),
                         odom_timeout_sec=self.timing.odom,
                         odom_source_age_sec=(self.get_clock().now().nanoseconds*1e-9-self.pose_stamp
                                              if self.pose is not None else None),
                         odom_receipt_age_sec=(now-self.pose_rx if self.pose is not None else None),
                         execution_mode=self.execution_mode,
                         collision_check_enabled=self.collision_check_enabled,
                         cruise_speed_mps=self.cfg['max_vx'],
                         no_progress_timeout_sec=None if self.execution_mode == 'replay' else 30.,
                         progress_warning=(getattr(self, 'progress_warning', '')
                                           if self.mission.phase in ('running', 'aligning') else ''),
                         replay_length_m=self.replay.length_m if self.replay is not None else None,
                         replay_ready=self.replay_ready(now)[0] if self.replay is not None else None,
                         replay_status=self.replay_status if self.replay is not None else None,
                         armed=bool(self.armed),
                         selected_map=self.map.map_id,
                         ready_to_arm=bool(self.gate_status.get('ready_to_arm', False)),
                         phase_label=label,
                         summary=f'{label}｜已完成 {self.mission.index}/{len(self.mission.goals)} 点｜{primary}',
                         can_start=can_start,
                         start_blockers=blockers, start_blocked_reason='；'.join(blockers),
                         localization_reason=str(self.map_status.get('reason', '尚无地图定位状态')),
                         gate_blocking=str(self.gate_status.get('blocking', '尚无门控状态')),
                         **self.feedback.status())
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
                label = Marker()
                label.header.frame_id, label.header.stamp = 'louti_map', stamp
                label.ns, label.id = 'patrol_goal_labels', index
                label.type, label.action = Marker.TEXT_VIEW_FACING, Marker.ADD
                label.pose.position.x, label.pose.position.y, label.pose.position.z = goal.position
                label.pose.position.z += .25
                label.pose.orientation.w = 1.
                label.scale.z = .22
                label.color = ColorRGBA(r=.1, g=.35, b=.9, a=1.)
                floor_name = next((floor.get('label', goal.floor_id) for floor in self.map.floors
                                   if floor['id'] == goal.floor_id), goal.floor_id)
                label.text = f'{index+1} · {floor_name}'
                markers.markers.append(label)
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
