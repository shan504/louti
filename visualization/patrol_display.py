#!/usr/bin/env python3
"""Floor-selecting Foxglove adapter. Never publishes robot commands or arming.

A click is resolved once against the selected saved-map floor and then carries
its map ID and floor ID into the mission queue. Raw source geometry is unchanged.
"""
import argparse
from array import array
import copy
import json
import math
import time

import numpy as np

MAP_FRAME = 'louti_map'
GROUND_FRAME = 'louti_map_ground'
FLOOR_FRAME = 'louti_selected_floor'
PREFIX = '/louti/patrol/'


def operator_error_text(error):
    """Translate operator mistakes without changing the validation contract."""
    text = str(error)
    outside = 'Target is outside observed, footprint-supported free floor; choose a visible free cell'
    if text.startswith(outside):
        # Keep map-supplied nearest-cell coordinates/distance when present.
        details = text[len(outside):].strip().strip(';：:')
        return '这里不在已验证的可选地面内，请点浅色可通行区域；未添加目标。' + (' ' + details if details else '')
    translations = (
        ('Click in the floor navigation panel', '请在右侧“楼层地图”窗口发布点位，不要在整栋楼视图中发布。'),
        ('Floor changed after this click', '楼层已切换，这次旧点击未添加；等当前楼层显示后重新点选。'),
        ('Click timestamp is stale or in the future', '点击时间与机器人时间不一致，点位未添加。'),
        ('Duplicate or out-of-order goal', '重复或过期点击未添加，请重新点选目标。'),
        ('Duplicate or out-of-order initial pose', '重复或过期的初始位姿未提交，请重新点选。'),
        ('Expected a pose on the selected floor plane', '请在所选楼层地面上点位置，并拖动指定朝向。'),
        ('Invalid clicked pose', '点击位姿无效，请重新在地面上点位置并拖动指定朝向。'),
        ('Unsupported target', '此处没有已测得的可通行地面，请在清晰的道路中间重新点选。'),
        ('Selected floor has no supported navigation cells', '这一层尚无已验证的可选地面，不能添加目标；需要检查该层地面提取结果。'),
        ('Selected floor has no walkable cells', '这一层尚无已验证的可选地面，已清空楼层视图；需要检查该层地面提取结果。'),
        ('Floor view exceeds display budget', '这一层视图超出显示容量，已清空该层显示；已有目标队列保留。'),
    )
    for prefix, message in translations:
        if text.startswith(prefix):
            if prefix.startswith('Selected floor') and '\n' in text:
                message += ' ' + text.split('\n', 1)[1]
            return message
    return text


class OperatorSummary:
    """Readable UI state. Receipt freshness never authorizes robot movement."""
    def __init__(self, selection, replay=False):
        self.selection = selection
        self.replay = bool(replay)
        self.streams = {}
        self.received = {}
        self.feedback = '等待定位状态；定位通过后，在右侧所选楼层的可通行地面添加巡检点。'
        if self.replay:
            self.feedback = '等待定位状态；定位通过后点击开始巡检，沿已保存轨迹连续行走。'
        self.feedback_number = 0
        self.command_sequence = -1
        self.seed_sequence = -1

    def event(self, text):
        self.feedback_number += 1
        self.feedback = str(text)

    def update(self, stream, value, now):
        self.streams[stream], self.received[stream] = value, float(now)
        if stream == 'mission':
            command = value.get('last_command', {})
            if isinstance(command, dict):
                sequence = command.get('seq', -1)
                if isinstance(sequence, int) and sequence > self.command_sequence:
                    self.command_sequence = sequence
                    if command.get('message'):
                        self.event(('已确认：' if command.get('accepted') else '未执行：') + str(command['message']))
        if stream == 'localization':
            sequence = value.get('seed_received_count', -1)
            if isinstance(sequence, int) and sequence > self.seed_sequence:
                self.seed_sequence = sequence
                if value.get('seed_status') == 'rejected':
                    self.event('初始位姿未通过：' + str(value.get('seed_error') or value.get('reason')))
                elif sequence > 0 and value.get('seed_status') == 'accepted':
                    self.event('已收到初始位姿，正在进行地图匹配；定位通过后才可开始巡检。')

    def fresh(self, stream, now, maximum=1.):
        return 0. <= now-self.received.get(stream, -math.inf) <= maximum

    def texts(self, now):
        mission = self.streams.get('mission', {})
        localization = self.streams.get('localization', {})
        mission_fresh, localization_fresh = self.fresh('mission', now), self.fresh('localization', now)
        floor = self.selection.floor
        selected = str(floor.get('label', floor['id']))
        phases = {'idle': '待命', 'preparing': '正在准备路线', 'ready': '运动预检中',
                  'running': '正在巡检', 'aligning': '到点对齐朝向', 'paused': '已暂停',
                  'fault': '已停止：需要处理原因', 'completed': '巡检完成'}
        phase = phases.get(mission.get('phase'), str(mission.get('phase', '等待状态'))) if mission_fresh else '状态超时 / 未连接'
        state = ['**轨迹回放　｜　任务：%s**' % phase] if self.replay else ['**点选：%s　｜　任务：%s**' % (selected, phase)]
        if not localization_fresh:
            state.append('定位：状态未收到或已超时，不能启动')
        elif not localization.get('valid'):
            state.append('定位未就绪：' + str(localization.get('reason', '请设置机器狗当前位置和朝向。')))
        else:
            state.append('定位：地图匹配已通过')
        gate_fresh = self.fresh('armed', now)
        armed = '状态未收到或已超时' if not gate_fresh else ('已启用' if self.streams.get('armed') else '未启用')
        state.append('运动门控：' + armed)
        if self.replay and mission_fresh:
            if mission.get('collision_check_enabled') is False:
                state.append('**点云碰撞停车：关闭（人工监护）**')
            elif mission.get('collision_check_enabled') is True:
                state.append('点云碰撞停车：开启')
        if not mission_fresh:
            state.append('下一步：等待任务状态；不能确认点位和运动状态。')
        else:
            if localization_fresh and localization.get('valid') and gate_fresh and mission.get('can_start'):
                next_step = '可以点击“开始巡检”，随后检查路线和运动门控。'
            elif mission.get('phase') in ('running', 'aligning', 'preparing', 'ready', 'fault'):
                next_step = str(mission.get('reason', '查看操作回执。'))
            else:
                next_step = '不能启动：' + str(mission.get('start_blocked_reason') or '等待最新定位和运动门控状态。')
            gate = self.streams.get('gate', {})
            if mission.get('phase') in ('preparing', 'ready') and self.fresh('gate', now) and gate.get('blocking'):
                next_step = '运动预检：' + str(gate['blocking'])
            clock = self.streams.get('clock')
            if clock is not None and not clock.get('ready'):
                next_step = '[点击校准浏览器时间](http://192.168.1.230:8767)，完成后返回点位面板。'
            state.append('下一步：' + next_step)
        goals = [] if self.replay else mission.get('goals', [])
        if not mission_fresh:
            queue = ['点位确认状态已超时；以下为最后收到的队列。'] if goals else ['等待巡检点位确认。']
        else:
            queue = ['已确认 %d 个巡检点（按编号执行）' % len(goals)]
        floor_view = self.streams.get('floor_view')
        if isinstance(floor_view, dict):
            count = int(floor_view.get('walkable_count', 0))
            queue.append('%s可通行地面单元：%d 个' % (selected, count))
            bounds = floor_view.get('xy_bounds')
            if bounds is not None and count:
                queue.append('范围：X %.2f～%.2f / Y %.2f～%.2f m' % tuple(bounds))
            if floor_view.get('error'):
                queue.append('**%s**' % floor_view['error'])
            else:
                queue.append('请点浅色可通行区域；灰色点云仅供观察。')
        if not goals and not self.replay:
            queue.append('右侧地图选择“2D 位姿”，点位置并拖动朝向。')
            queue.append('添加成功后，这里和地图上会同时出现编号。')
        elif self.replay:
            queue = ['沿保存轨迹连续执行；无需逐个添加目标。']
        for index, goal in enumerate(goals):
            point = goal.get('position', [])
            if len(point) != 3:
                continue
            label = self.selection.floors.get(goal.get('floor_id'), {}).get('label', goal.get('floor_id', '?'))
            progress = '已完成' if goal.get('completed') else '待执行'
            queue.append('%d. %s  X %.2f / Y %.2f m  朝向 %.0f°  %s' % (
                index+1, label, point[0], point[1], math.degrees(float(goal.get('yaw', 0.))), progress))
        feedback = '**操作回执 #%d**  \n%s' % (self.feedback_number, self.feedback)
        return '  \n'.join(state), '  \n'.join(queue), feedback


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def bounded_points(points, limit=220000):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] not in (3, 4):
        raise ValueError('Expected XYZ or XYZI map points')
    if not np.isfinite(points).all():
        raise ValueError('Map points must be finite')
    if points.shape[1] == 3:
        points = np.column_stack((points, np.zeros(len(points), dtype=np.float32)))
    if len(points) > limit:
        points = points[np.linspace(0, len(points)-1, limit, dtype=np.int64)]
    return np.asarray(points, dtype='<f4').copy()


class FloorSelection:
    """ROS-free click semantics, including stale-click rejection on floor change."""
    def __init__(self, saved_map, now_ns):
        self.map = saved_map
        self.floors = {str(f['id']): dict(f) for f in saved_map.floors}
        if not self.floors or any(not math.isfinite(float(f['z'])) for f in self.floors.values()):
            raise ValueError('Map needs finite floor elevations')
        self.selected = next(iter(self.floors))
        self.generation = 1
        self.selected_since_ns = int(now_ns)

    @property
    def floor(self):
        return self.floors[self.selected]

    def select(self, floor_id, now_ns):
        if floor_id not in self.floors:
            raise ValueError('Unknown floor: ' + str(floor_id))
        if floor_id != self.selected:
            self.selected = floor_id
            self.generation += 1
            self.selected_since_ns = int(now_ns)
            return True
        return False

    def resolve(self, frame, xyz, quaternion, source_ns, now_ns, uncertainty_ns=0):
        if frame != FLOOR_FRAME:
            raise ValueError('Click in the floor navigation panel with frame ' + FLOOR_FRAME)
        uncertainty_ns = int(uncertainty_ns)
        if uncertainty_ns < 0:
            raise ValueError('Invalid click clock uncertainty')
        if source_ns <= 0 or source_ns-uncertainty_ns < self.selected_since_ns:
            raise ValueError('Floor changed after this click; wait for the floor view and click again')
        if not (-.1 <= (now_ns-source_ns-uncertainty_ns)*1e-9
                and (now_ns-source_ns+uncertainty_ns)*1e-9 <= 5.):
            raise ValueError('Click timestamp is stale or in the future')
        xyz, quat = np.asarray(xyz, dtype=float), np.asarray(quaternion, dtype=float)
        if xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all() or not np.isfinite(quat).all():
            raise ValueError('Invalid clicked pose')
        if abs(xyz[2]) > .15 or abs(np.linalg.norm(quat)-1.) > .01:
            raise ValueError('Expected a pose on the selected floor plane')
        x, y, z, w = quat
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        position = np.asarray(self.map.snap_goal(self.selected, float(xyz[0]), float(xyz[1])), dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('Map could not resolve a supported goal')
        return {'map_id': self.map.map_id, 'floor_id': self.selected,
                'position': position.tolist(), 'yaw': yaw,
                'selected_generation': self.generation}

    def cloud(self):
        points = bounded_points(self.map.floor_cloud(self.selected), 100000)
        points[:, 2] -= float(self.floor['z'])
        return points

    def view(self):
        """Prepare all floor layers together, never reuse the previous floor."""
        floor = self.floor
        resolution = float(getattr(self.map, 'metadata', {}).get('resolution', .15))
        if not math.isfinite(resolution) or resolution <= 0:
            resolution = .15
        empty_grid = {'origin': [0., 0.], 'resolution': resolution,
                      'width': 1, 'height': 1, 'data': np.full((1, 1), -1, dtype=np.int8)}
        stats = {'floor_id': self.selected, 'walkable_count': 0, 'xy_bounds': None,
                 'ground_z': float(floor['z']), 'error': None, 'error_detail': None}
        try:
            index = next(i for i, value in enumerate(self.map.floors) if value['id'] == self.selected)
            nodes = np.asarray(self.map.nodes, dtype=float)
            membership = np.asarray(self.map.node_floor)
            if nodes.ndim != 2 or nodes.shape[1] != 3 or membership.shape != (len(nodes),):
                raise ValueError('Saved floor navigation nodes are invalid')
            selected = nodes[membership == index].copy()
            if not len(selected):
                raise ValueError('Selected floor has no walkable cells')
            if not np.isfinite(selected).all():
                raise ValueError('Saved floor navigation nodes are invalid')
            stats['walkable_count'] = len(selected)
            stats['xy_bounds'] = [float(selected[:,0].min()), float(selected[:,0].max()),
                                  float(selected[:,1].min()), float(selected[:,1].max())]
            cloud = self.cloud()
            grid = self.map.floor_grid(self.selected)
            width, height = int(grid['width']), int(grid['height'])
            if width <= 0 or height <= 0 or np.asarray(grid['data']).shape != (height, width):
                raise ValueError('Saved floor display grid is invalid')
            # A plan-view overlay of precisely the graph's XY cell centers;
            # no dilation, interpolation, distant snapping or extra free cells.
            selected[:,2] = .03
            return cloud, grid, selected, stats
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            stats['error_detail'] = str(exc)
            stats['error'] = operator_error_text(exc)
            return np.empty((0,4), dtype=np.float32), empty_grid, np.empty((0,3)), stats

    def status(self):
        return {'map_id': self.map.map_id, 'selected_floor': self.selected,
                'selected_generation': self.generation,
                'selected_since_ns': self.selected_since_ns,
                'ground_z': float(self.floor['z']), 'floors': list(self.floors.values()),
                'click_frame': FLOOR_FRAME, 'automatic_goal_height': True}


def main(args=None):
    from pathlib import Path
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TransformStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String, Bool
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker, MarkerArray
    from louti_bringup.patrol_map import PatrolMap
    from louti_bringup.geometry import transform, matrix_quaternion
    from display_core import decode_cloud
    from operator_clock import OperatorClock

    parser = argparse.ArgumentParser(description='Saved-map floor selection and click adaptation')
    parser.add_argument('--map', required=True)
    parser.add_argument('--clock-port', type=int, default=8767)
    parser.add_argument('--replay', action='store_true',
                        help='Saved-trajectory view only: no floor clicks, clock server or live point-cloud display')
    options, ros_args = parser.parse_known_args(args)
    saved_map = PatrolMap(Path(options.map))
    rclpy.init(args=ros_args)

    class PatrolDisplay(Node):
        def __init__(self):
            super().__init__('louti_patrol_display')
            self.replay = bool(options.replay)
            self.selection = FloorSelection(saved_map, self.get_clock().now().nanoseconds)
            self.ui = OperatorSummary(self.selection, replay=self.replay)
            self.operator_clock = None
            if not self.replay:
                self.operator_clock = OperatorClock(lambda: self.get_clock().now().nanoseconds)
                self.operator_clock.start_server(host='0.0.0.0', port=options.clock_port)
            self.reason, self.last_goal = '等待地图定位；请选择目标楼层，在可通行地面添加巡检点。', None
            if self.replay:
                self.reason = '轨迹回放模式：等待定位确认，随后可以开始沿保存轨迹行走。'
            self.error_detail = None
            self.last_seed_ns = self.last_goal_ns = 0
            self.mission_goals = []
            self.alignment = self.live_odom = self.pending_live_cloud = None
            self.map_valid, self.map_valid_rx = False, 0.
            self.map_subscribers = -1
            self.floor_stats = None
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map_pub = self.create_publisher(PointCloud2, PREFIX+'map_cloud', latched)
            self.floor_pub = self.create_publisher(PointCloud2, PREFIX+'floor_cloud', latched)
            self.grid_pub = self.create_publisher(OccupancyGrid, PREFIX+'floor_grid', latched)
            self.walkable_pub = self.create_publisher(MarkerArray, PREFIX+'floor_walkable', latched)
            self.tf_pub = self.create_publisher(TFMessage, PREFIX+'tf', latched)
            self.status_pub = self.create_publisher(String, PREFIX+'display_status', latched)
            self.ui_publishers = [self.create_publisher(String, PREFIX+name, latched)
                                  for name in ('ui_state', 'ui_queue', 'ui_feedback')]
            self.goal_pub = self.create_publisher(String, PREFIX+'goal_request', 10)
            self.seed_pub = self.create_publisher(PoseWithCovarianceStamped, PREFIX+'initialpose_map', 10)
            self.floor_goals_pub = self.create_publisher(MarkerArray, PREFIX+'floor_goals', latched)
            self.floor_robot_pub = self.create_publisher(MarkerArray, PREFIX+'floor_robot', 2)
            self.live_cloud_pub = self.create_publisher(PointCloud2, PREFIX+'floor_live_cloud', qos_profile_sensor_data)
            if not self.replay:
                self.create_subscription(String, PREFIX+'floor', self.select_floor, 10)
                self.create_subscription(PoseStamped, PREFIX+'goal', self.goal, 10)
                self.create_subscription(PoseWithCovarianceStamped, PREFIX+'initialpose', self.seed, 10)
            self.create_subscription(String, PREFIX+'status', self.mission_status, 10)
            self.create_subscription(String, PREFIX+'localization_status', self.localization_status, 10)
            self.create_subscription(String, '/louti/gate_status', self.gate_status, 10)
            self.create_subscription(Bool, '/louti/armed', self.armed_status, 10)
            self.create_subscription(TransformStamped, PREFIX+'alignment', self.aligned, latched)
            self.create_subscription(Bool, PREFIX+'localization_valid', self.validity, 10)
            if not self.replay:
                self.create_subscription(Odometry, '/louti/body_odom', self.body, qos_profile_sensor_data)
                self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.live_cloud,
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
            self.map_message = self.make_cloud(bounded_points(saved_map.cloud), MAP_FRAME)
            if self.replay:
                self.publish_floor_tf()
                self.publish_status()
            else:
                self.refresh_floor()
            self.create_timer(.5, self.tick)

        def make_cloud(self, points, frame):
            out = PointCloud2()
            out.header.frame_id, out.header.stamp = frame, self.get_clock().now().to_msg()
            out.height, out.width = 1, len(points)
            out.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                          for i, name in enumerate(('x', 'y', 'z', 'intensity'))]
            out.point_step, out.row_step, out.is_dense = 16, len(points)*16, True
            out.data = array('B', points.astype('<f4', copy=False).tobytes())
            return out

        def refresh_floor(self):
            cloud, grid, walkable, stats = self.selection.view()
            floor_message = self.make_cloud(cloud, FLOOR_FRAME)
            out = OccupancyGrid()
            out.header.frame_id, out.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
            out.info.resolution = float(grid['resolution'])
            out.info.width, out.info.height = int(grid['width']), int(grid['height'])
            out.info.origin.position.x, out.info.origin.position.y = map(float, grid['origin'][:2])
            out.info.origin.orientation.w = 1.
            out.data = array('b', np.asarray(grid['data'], dtype=np.int8).reshape(-1).tobytes())
            clear = Marker()
            clear.header.frame_id, clear.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
            clear.action = Marker.DELETEALL
            markers = [clear]
            if len(walkable):
                cells = Marker()
                cells.header = copy.deepcopy(clear.header)
                cells.ns, cells.id, cells.type, cells.action = 'verified_floor_cells', 0, Marker.CUBE_LIST, Marker.ADD
                cells.pose.orientation.w = 1.
                cells.scale.x = cells.scale.y = float(grid['resolution']) * .9
                cells.scale.z = .025
                cells.color.r, cells.color.g, cells.color.b, cells.color.a = .03, .95, .32, .95
                cells.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in walkable]
                markers.append(cells)
            # Replace every cached layer only after all new layers are built.
            # An empty/invalid floor produces explicit empty layers above.
            self.floor_message, self.grid_message = floor_message, out
            self.walkable_message, self.floor_stats = MarkerArray(markers=markers), stats
            self.ui.update('floor_view', stats, time.monotonic())
            if stats['error']:
                self.error_detail, self.reason = stats['error_detail'], stats['error']
                self.ui.event(self.reason)
            self.publish_floor_tf()
            self.floor_pub.publish(self.floor_message)
            self.grid_pub.publish(self.grid_message)
            self.walkable_pub.publish(self.walkable_message)
            self.live_cloud_pub.publish(self.make_cloud(np.empty((0,4), dtype=np.float32), FLOOR_FRAME))
            self.draw_goals()
            self.draw_live()
            self.publish_status()

        def select_floor(self, msg):
            try:
                self.error_detail = None
                if self.selection.select(msg.data.strip(), self.get_clock().now().nanoseconds):
                    self.reason = '已切换到%s；在右侧楼层地图点位置并拖动确定朝向。' % self.selection.floor.get('label', self.selection.selected)
                    self.ui.event(self.reason)
                    self.refresh_floor()
                else:
                    self.reason = '当前已是%s，所有新目标将添加到这一楼层。' % self.selection.floor.get('label', self.selection.selected)
                    self.ui.event(self.reason)
                    self.publish_status()
            except (ValueError, TypeError) as exc:
                self.reject(exc)

        def resolve(self, header, pose):
            p, q = pose.position, pose.orientation
            now = self.get_clock().now().nanoseconds
            corrected, uncertainty = self.operator_clock.translate(stamp_ns(header.stamp), now)
            return self.selection.resolve(header.frame_id, [p.x,p.y,p.z], [q.x,q.y,q.z,q.w],
                                          corrected, now, uncertainty)

        def goal(self, msg):
            try:
                source_ns = stamp_ns(msg.header.stamp)
                if source_ns <= self.last_goal_ns:
                    raise ValueError('Duplicate or out-of-order goal')
                target = self.resolve(msg.header, msg.pose)
                self.goal_pub.publish(String(data=json.dumps(target)))
                self.last_goal, self.last_goal_ns = target, source_ns
                self.error_detail = None
                self.reason = '已提交目标，等待任务节点确认编号；添加目标不会启动运动。'
                self.ui.event(self.reason)
                self.publish_status()
            except (ValueError, TypeError) as exc:
                self.reject(exc)

        def seed(self, msg):
            try:
                source_ns = stamp_ns(msg.header.stamp)
                if source_ns <= self.last_seed_ns:
                    raise ValueError('Duplicate or out-of-order initial pose')
                target = self.resolve(msg.header, msg.pose.pose)
                out = copy.deepcopy(msg)
                out.header.frame_id = MAP_FRAME
                # This is an operator action already validated against the
                # independent browser clock handshake, not a sensor reading.
                out.header.stamp = self.get_clock().now().to_msg()
                p, q = out.pose.pose.position, out.pose.pose.orientation
                p.x, p.y, p.z = target['position']
                q.x = q.y = 0.
                q.z, q.w = math.sin(target['yaw']/2), math.cos(target['yaw']/2)
                covariance = np.asarray(out.pose.covariance, dtype=float)
                if covariance.shape != (36,) or not np.isfinite(covariance).all():
                    raise ValueError('Invalid initial pose covariance')
                covariance[14] = max(covariance[14], .10**2)
                out.pose.covariance = covariance.tolist()
                self.seed_pub.publish(out)
                self.last_seed_ns = source_ns
                self.error_detail = None
                self.reason = '已提交当前楼层的三维初始位姿，等待地图匹配确认。'
                self.ui.event(self.reason)
                self.publish_status()
            except (ValueError, TypeError) as exc:
                self.reject(exc)

        def mission_status(self, msg):
            try:
                data = json.loads(msg.data)
                if data.get('map_id') != saved_map.map_id:
                    return
                goals = [] if self.replay else data.get('goals', [])
                if not isinstance(goals, list) or len(goals) > 1000:
                    raise ValueError('Invalid goal status')
                for goal in goals:
                    if not isinstance(goal, dict) or goal.get('floor_id') not in self.selection.floors:
                        raise ValueError('Invalid goal floor')
                    position = np.asarray(goal.get('position'), dtype=float)
                    if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(float(goal.get('yaw', 0.))):
                        raise ValueError('Invalid goal pose')
                self.mission_goals = goals
                self.ui.update('mission', data, time.monotonic())
                if not self.replay:
                    self.draw_goals()
                self.publish_status()
            except (ValueError, TypeError, KeyError):
                return

        def localization_status(self, msg):
            try:
                data = json.loads(msg.data)
                if data.get('map_id') == saved_map.map_id:
                    self.ui.update('localization', data, time.monotonic())
            except (ValueError, TypeError, AttributeError):
                return

        def gate_status(self, msg):
            try:
                data = json.loads(msg.data)
                if isinstance(data, dict):
                    self.ui.update('gate', data, time.monotonic())
            except (ValueError, TypeError):
                return

        def armed_status(self, msg):
            self.ui.update('armed', bool(msg.data), time.monotonic())

        def draw_goals(self):
            markers = []
            clear = Marker()
            clear.action = Marker.DELETEALL
            clear.header.frame_id, clear.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
            markers.append(clear)
            for i, goal in enumerate(self.mission_goals):
                if goal.get('floor_id') != self.selection.selected:
                    continue
                xyz = np.asarray(goal.get('position', []), dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    continue
                arrow = Marker()
                arrow.header.frame_id, arrow.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
                arrow.ns, arrow.id, arrow.type, arrow.action = 'floor_goals', 3*i, Marker.ARROW, Marker.ADD
                arrow.pose.position.x, arrow.pose.position.y = map(float, xyz[:2])
                arrow.pose.position.z = float(xyz[2]-self.selection.floor['z'])+.04
                yaw = float(goal.get('yaw', 0.))
                arrow.pose.orientation.z, arrow.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
                arrow.scale.x, arrow.scale.y, arrow.scale.z = .55, .13, .13
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = (0.2, .9, .3, 1.) if goal.get('completed') else (1., .55, .05, 1.)
                markers.append(arrow)
                base = copy.deepcopy(arrow)
                base.id, base.type = 3*i+1, Marker.CYLINDER
                base.pose.orientation.z, base.pose.orientation.w = 0., 1.
                base.scale.x = base.scale.y = .33
                base.scale.z = .04
                base.pose.position.z = arrow.pose.position.z+.1
                base.color.r, base.color.g, base.color.b, base.color.a = .06, .08, .12, 1.
                markers.append(base)
                label = copy.deepcopy(arrow)
                label.id, label.type, label.text = 3*i+2, Marker.TEXT_VIEW_FACING, str(i+1)
                label.scale.z, label.pose.position.z = .32, arrow.pose.position.z+.24
                label.pose.orientation.z, label.pose.orientation.w = 0., 1.
                label.color.r = label.color.g = label.color.b = label.color.a = 1.
                markers.append(label)
            self.floor_goals_pub.publish(MarkerArray(markers=markers))

        def aligned(self, msg):
            if msg.header.frame_id != MAP_FRAME or msg.child_frame_id != 'louti_world':
                return
            p, q = msg.transform.translation, msg.transform.rotation
            try:
                self.alignment = transform([p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
            except ValueError:
                self.alignment = None

        def validity(self, msg):
            self.map_valid, self.map_valid_rx = bool(msg.data), time.monotonic()

        def body(self, msg):
            if msg.header.frame_id == 'louti_world':
                self.live_odom = msg

        def live_cloud(self, raw):
            if self.replay:
                return
            self.pending_live_cloud = raw

        def live_ready(self):
            return (self.alignment is not None and self.map_valid
                    and time.monotonic()-self.map_valid_rx < .5)

        def draw_live(self):
            if self.replay:
                return
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers = [clear]
            now = self.get_clock().now().nanoseconds
            if self.live_ready() and self.live_odom is not None:
                msg = self.live_odom
                if -.1 <= (now-stamp_ns(msg.header.stamp))*1e-9 < .5:
                    p, q = msg.pose.pose.position, msg.pose.pose.orientation
                    try:
                        body = self.alignment @ transform([p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
                        floor_body_z = float(self.selection.floor['z']) + saved_map.body_height
                        if abs(body[2,3]-floor_body_z) < .8:
                            marker = Marker()
                            marker.header.frame_id, marker.header.stamp = FLOOR_FRAME, msg.header.stamp
                            marker.ns, marker.id, marker.type, marker.action = 'floor_robot', 0, Marker.ARROW, Marker.ADD
                            marker.pose.position.x, marker.pose.position.y = map(float, body[:2,3])
                            marker.pose.position.z = float(body[2,3]-self.selection.floor['z'])
                            q = matrix_quaternion(body[:3,:3])
                            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = map(float, q)
                            marker.scale.x, marker.scale.y, marker.scale.z = .45, .18, .18
                            marker.color.r, marker.color.g, marker.color.b, marker.color.a = .15, .85, 1., 1.
                            marker.lifetime.sec = 1
                            markers.append(marker)
                    except ValueError:
                        pass
            self.floor_robot_pub.publish(MarkerArray(markers=markers))
            pending, self.pending_live_cloud = self.pending_live_cloud, None
            points = np.empty((0,4), dtype=np.float32)
            if self.live_ready() and pending is not None:
                msg = deserialize_message(pending, PointCloud2)
                if msg.header.frame_id == 'louti_world' and -.1 <= (now-stamp_ns(msg.header.stamp))*1e-9 < .5:
                    try:
                        points = bounded_points(decode_cloud(msg), 12000)
                        points[:,:3] = points[:,:3] @ self.alignment[:3,:3].T + self.alignment[:3,3]
                        z = float(self.selection.floor['z'])
                        higher = [float(f['z']) for f in saved_map.floors if float(f['z']) > z+.1]
                        ceiling = min(1.5, min(higher)-z-.15) if higher else 1.5
                        points = points[(points[:,2] >= z-.1) & (points[:,2] <= z+ceiling)]
                        points[:,2] -= z
                    except ValueError:
                        points = np.empty((0,4), dtype=np.float32)
            self.live_cloud_pub.publish(self.make_cloud(points, FLOOR_FRAME))

        def publish_floor_tf(self):
            transforms = []
            references = [(GROUND_FRAME, saved_map.floors[0]['z'])]
            if not self.replay:
                references.append((FLOOR_FRAME, self.selection.floor['z']))
            for child, z in references:
                tf = TransformStamped()
                tf.header.frame_id = MAP_FRAME
                # The whole-map ground is fixed. The selected-floor origin can
                # change, so publish it with the current time; right-panel data
                # already uses that floor's local frame and needs no old TF.
                if child == FLOOR_FRAME:
                    tf.header.stamp = self.get_clock().now().to_msg()
                tf.child_frame_id = child
                tf.transform.translation.z, tf.transform.rotation.w = float(z), 1.
                transforms.append(tf)
            self.tf_pub.publish(TFMessage(transforms=transforms))

        def reject(self, error):
            self.error_detail = str(error)
            self.reason = operator_error_text(error)
            self.ui.event('未添加 / 未提交：' + self.reason)
            self.get_logger().warning(self.reason)
            self.publish_status()

        def publish_status(self):
            data = self.selection.status()
            clock = self.operator_clock.status() if self.operator_clock is not None else {
                'ready': True, 'reason': '轨迹回放无需点位时间校准', 'disabled': True}
            data.update(reason=self.reason, last_goal=self.last_goal, motion_command=False,
                        operator_clock=clock, error_detail=self.error_detail,
                        floor_navigation=self.floor_stats, replay=self.replay)
            self.ui.update('clock', clock, time.monotonic())
            self.status_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))
            for publisher, text in zip(self.ui_publishers, self.ui.texts(time.monotonic())):
                publisher.publish(String(data=text))

        def tick(self):
            count = self.map_pub.get_subscription_count()
            if count != self.map_subscribers:
                self.map_pub.publish(self.map_message)
                if not self.replay:
                    self.floor_pub.publish(self.floor_message)
                    self.grid_pub.publish(self.grid_message)
                    self.walkable_pub.publish(self.walkable_message)
                self.map_subscribers = count
            self.publish_floor_tf()
            if not self.replay:
                self.draw_live()
            self.publish_status()

    node = PatrolDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.operator_clock is not None:
            node.operator_clock.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
