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

    def resolve(self, frame, xyz, quaternion, source_ns, now_ns):
        if frame != FLOOR_FRAME:
            raise ValueError('Click in the floor navigation panel with frame ' + FLOOR_FRAME)
        if source_ns <= 0 or source_ns < self.selected_since_ns:
            raise ValueError('Floor changed after this click; wait for the floor view and click again')
        if not -.1 <= (now_ns-source_ns)*1e-9 <= 5.:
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
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String, Bool
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker, MarkerArray
    from louti_bringup.patrol_map import PatrolMap
    from louti_bringup.geometry import transform, matrix_quaternion
    from display_core import decode_cloud

    parser = argparse.ArgumentParser(description='Saved-map floor selection and click adaptation')
    parser.add_argument('--map', required=True)
    options, ros_args = parser.parse_known_args(args)
    saved_map = PatrolMap(Path(options.map))
    rclpy.init(args=ros_args)

    class PatrolDisplay(Node):
        def __init__(self):
            super().__init__('louti_patrol_display')
            self.selection = FloorSelection(saved_map, self.get_clock().now().nanoseconds)
            self.reason, self.last_goal = '选择楼层；先设置机器狗当前位姿，再添加巡检点。', None
            self.last_seed_ns = self.last_goal_ns = 0
            self.mission_goals = []
            self.alignment = self.live_odom = self.pending_live_cloud = None
            self.map_valid, self.map_valid_rx = False, 0.
            self.map_subscribers = -1
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.map_pub = self.create_publisher(PointCloud2, PREFIX+'map_cloud', latched)
            self.floor_pub = self.create_publisher(PointCloud2, PREFIX+'floor_cloud', latched)
            self.grid_pub = self.create_publisher(OccupancyGrid, PREFIX+'floor_grid', latched)
            self.tf_pub = self.create_publisher(TFMessage, PREFIX+'tf', latched)
            self.status_pub = self.create_publisher(String, PREFIX+'display_status', latched)
            self.goal_pub = self.create_publisher(String, PREFIX+'goal_request', 10)
            self.seed_pub = self.create_publisher(PoseWithCovarianceStamped, PREFIX+'initialpose_map', 10)
            self.floor_goals_pub = self.create_publisher(MarkerArray, PREFIX+'floor_goals', latched)
            self.floor_robot_pub = self.create_publisher(MarkerArray, PREFIX+'floor_robot', 2)
            self.live_cloud_pub = self.create_publisher(PointCloud2, PREFIX+'floor_live_cloud', qos_profile_sensor_data)
            self.create_subscription(String, PREFIX+'floor', self.select_floor, 10)
            self.create_subscription(PoseStamped, PREFIX+'goal', self.goal, 10)
            self.create_subscription(PoseWithCovarianceStamped, PREFIX+'initialpose', self.seed, 10)
            self.create_subscription(String, PREFIX+'status', self.mission_status, 10)
            self.create_subscription(TransformStamped, PREFIX+'alignment', self.aligned, latched)
            self.create_subscription(Bool, PREFIX+'localization_valid', self.validity, 10)
            self.create_subscription(Odometry, '/louti/body_odom', self.body, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.live_cloud,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
            self.map_message = self.make_cloud(bounded_points(saved_map.cloud), MAP_FRAME)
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
            self.floor_message = self.make_cloud(self.selection.cloud(), FLOOR_FRAME)
            grid = saved_map.floor_grid(self.selection.selected)
            out = OccupancyGrid()
            out.header.frame_id, out.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
            out.info.resolution = float(grid['resolution'])
            out.info.width, out.info.height = int(grid['width']), int(grid['height'])
            out.info.origin.position.x, out.info.origin.position.y = map(float, grid['origin'][:2])
            out.info.origin.orientation.w = 1.
            out.data = array('b', np.asarray(grid['data'], dtype=np.int8).reshape(-1).tobytes())
            self.grid_message = out
            self.publish_floor_tf()
            self.floor_pub.publish(self.floor_message)
            self.grid_pub.publish(self.grid_message)
            self.draw_goals()
            self.publish_status()

        def select_floor(self, msg):
            try:
                if self.selection.select(msg.data.strip(), self.get_clock().now().nanoseconds):
                    self.reason = '已切换楼层；在当前楼层地图点位置并拖动确定朝向。'
                    self.refresh_floor()
            except (ValueError, TypeError) as exc:
                self.reject(exc)

        def resolve(self, header, pose):
            p, q = pose.position, pose.orientation
            return self.selection.resolve(header.frame_id, [p.x,p.y,p.z], [q.x,q.y,q.z,q.w],
                                          stamp_ns(header.stamp), self.get_clock().now().nanoseconds)

        def goal(self, msg):
            try:
                source_ns = stamp_ns(msg.header.stamp)
                if source_ns <= self.last_goal_ns:
                    raise ValueError('Duplicate or out-of-order goal')
                target = self.resolve(msg.header, msg.pose)
                self.goal_pub.publish(String(data=json.dumps(target)))
                self.last_goal, self.last_goal_ns = target, source_ns
                self.reason = '目标已发送，接收结果见任务状态；添加目标不会启动运动。'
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
                self.reason = '已提交当前楼层的三维初始位姿，等待地图匹配确认。'
                self.publish_status()
            except (ValueError, TypeError) as exc:
                self.reject(exc)

        def mission_status(self, msg):
            try:
                data = json.loads(msg.data)
                if data.get('map_id') != saved_map.map_id:
                    return
                goals = data.get('goals', [])
                if not isinstance(goals, list) or len(goals) > 1000:
                    raise ValueError('Invalid goal status')
                for goal in goals:
                    if not isinstance(goal, dict) or goal.get('floor_id') not in self.selection.floors:
                        raise ValueError('Invalid goal floor')
                    position = np.asarray(goal.get('position'), dtype=float)
                    if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(float(goal.get('yaw', 0.))):
                        raise ValueError('Invalid goal pose')
                self.mission_goals = goals
                self.draw_goals()
            except (ValueError, TypeError, KeyError):
                return

        def draw_goals(self):
            markers = []
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers.append(clear)
            for i, goal in enumerate(self.mission_goals):
                if goal.get('floor_id') != self.selection.selected:
                    continue
                xyz = np.asarray(goal.get('position', []), dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    continue
                arrow = Marker()
                arrow.header.frame_id, arrow.header.stamp = FLOOR_FRAME, self.get_clock().now().to_msg()
                arrow.ns, arrow.id, arrow.type, arrow.action = 'floor_goals', 2*i, Marker.ARROW, Marker.ADD
                arrow.pose.position.x, arrow.pose.position.y = map(float, xyz[:2])
                arrow.pose.position.z = float(xyz[2]-self.selection.floor['z'])
                yaw = float(goal.get('yaw', 0.))
                arrow.pose.orientation.z, arrow.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
                arrow.scale.x, arrow.scale.y, arrow.scale.z = .35, .07, .07
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1., .65, .1, 1.
                markers.append(arrow)
                label = copy.deepcopy(arrow)
                label.id, label.type, label.text = 2*i+1, Marker.TEXT_VIEW_FACING, str(i+1)
                label.scale.z, label.pose.position.z = .20, arrow.pose.position.z+.25
                label.pose.orientation.z, label.pose.orientation.w = 0., 1.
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
            self.pending_live_cloud = raw

        def live_ready(self):
            return (self.alignment is not None and self.map_valid
                    and time.monotonic()-self.map_valid_rx < .5)

        def draw_live(self):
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
            for child, z in ((GROUND_FRAME, saved_map.floors[0]['z']),
                             (FLOOR_FRAME, self.selection.floor['z'])):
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
            self.reason = str(error)
            self.get_logger().warning(self.reason)
            self.publish_status()

        def publish_status(self):
            data = self.selection.status()
            data.update(reason=self.reason, last_goal=self.last_goal, motion_command=False)
            self.status_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))

        def tick(self):
            count = self.map_pub.get_subscription_count()
            if count != self.map_subscribers:
                self.map_pub.publish(self.map_message)
                self.floor_pub.publish(self.floor_message)
                self.grid_pub.publish(self.grid_message)
                self.map_subscribers = count
            self.publish_floor_tf()
            self.draw_live()
            self.publish_status()

    node = PatrolDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
