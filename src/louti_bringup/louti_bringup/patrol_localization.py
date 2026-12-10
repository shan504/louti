"""Seeded full-SE(3) scan-to-saved-map localization for the indoor project.

This is bounded, trimmed point-to-point ICP, NOT GICP.  The independent farm
implementation was read as an architectural reference (pinned farm commit
3e983595610eb91096babf836774110aa48463ff); no farm files are imported or changed.
In particular, work is bounded away from ROS callbacks, repeated confirmations
are required, and an accepted registration is not permission to move.
"""
from dataclasses import dataclass, field
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from scipy.spatial import cKDTree

from .geometry import imu_from_lidar, load_mount, matrix_quaternion, transform


MAP_FRAME = 'louti_map'
WORLD_FRAME = 'louti_world'


def cloud_header(raw):
    """CDR1 PointCloud2 Header only; no conversion of the large point array."""
    if not isinstance(raw, bytes) or len(raw) < 17 or raw[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Invalid CDR1 PointCloud2 header')
    endian = '<' if raw[:2] == b'\x00\x01' else '>'
    seconds, nanoseconds, size = struct.unpack_from(endian+'iII', raw, 4)
    if seconds < 0 or not 0 <= nanoseconds < 1000000000 or not 1 <= size <= 1024 or 16+size > len(raw):
        raise ValueError('Invalid cloud timestamp or frame length')
    frame = raw[16:16+size]
    if frame[-1] != 0 or b'\x00' in frame[:-1]:
        raise ValueError('Invalid cloud frame')
    if frame[:-1] != WORLD_FRAME.encode():
        raise ValueError('Unexpected cloud coordinate frame')
    return seconds+nanoseconds*1e-9


def checked_transform(value):
    out = np.asarray(value, dtype=float)
    if (out.shape != (4, 4) or not np.isfinite(out).all()
            or not np.allclose(out[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-5)
            or abs(np.linalg.det(out[:3, :3])-1.) > 1e-5):
        raise ValueError('Expected a finite rigid transform')
    return out.copy()


def apply_transform(points, value):
    return np.asarray(points)[:, :3] @ value[:3, :3].T + value[:3, 3]


def transform_difference(a, b, body_position=None):
    a, b = checked_transform(a), checked_transform(b)
    p = np.zeros(3) if body_position is None else np.asarray(body_position, dtype=float)
    distance = np.linalg.norm(a[:3, :3] @ p + a[:3, 3] - b[:3, :3] @ p - b[:3, 3])
    angle = math.acos(float(np.clip((np.trace(a[:3, :3].T @ b[:3, :3])-1.)/2., -1., 1.)))
    return float(distance), float(angle)


def bounded_voxels(points, voxel, limit):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('Expected XYZ points')
    points = points[np.isfinite(points[:, :3]).all(axis=1), :3]
    if not len(points):
        return np.empty((0, 3))
    _, indexes = np.unique(np.floor(points/voxel).astype(np.int64), axis=0, return_index=True)
    points = points[np.sort(indexes)]
    if len(points) > limit:
        points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
    return np.ascontiguousarray(points)


def rigid_fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, b-rotation @ a
    return out


def seed_alignment(map_body, world_body, floors, body_height):
    """Require an explicit unambiguous floor seed; never guess a floor from XY."""
    map_body, world_body = checked_transform(map_body), checked_transform(world_body)
    z = float(map_body[2, 3])
    matching = [floor for floor in floors
                if abs(z-float(floor.get('body_z', float(floor['z'])+body_height))) <= .40]
    if len(matching) != 1:
        raise ValueError('Initial pose must identify exactly one mapped floor at body height')
    result = map_body @ np.linalg.inv(world_body)
    # Saved and live LIO worlds are gravity aligned. A contradictory 2D seed
    # must not silently tilt the saved building relative to gravity.
    tilt = math.acos(float(np.clip(result[2, 2], -1., 1.)))
    if tilt > math.radians(12):
        raise ValueError('Initial pose contradicts live gravity/body orientation')
    return checked_transform(result), str(matching[0]['id'])


def validate_calibration(metadata, live_imu_lidar, live_body_lidar):
    """A saved body trajectory must use exactly this robot's live sensor mount."""
    calibration = metadata.get('calibration', {})
    for key, expected in (('imu_from_lidar', live_imu_lidar),
                          ('lidar_from_body', np.linalg.inv(live_body_lidar))):
        if key not in calibration:
            raise ValueError('Saved map lacks its actual sensor calibration: '+key)
        saved = checked_transform(calibration[key])
        if not np.allclose(saved, checked_transform(expected), atol=1e-5, rtol=0.):
            raise ValueError('Saved map calibration differs from live hardware: '+key)


@dataclass
class Match:
    accepted: bool
    matrix: np.ndarray
    reason: str
    fitness: float = 0.
    rmse: float = math.inf
    correspondences: int = 0
    condition_ratio: float = 0.
    position_std_m: float = math.inf
    rotation_std_rad: float = math.inf
    source_count: int = 0
    target_count: int = 0


class ICPMatcher:
    """Local seeded registration; bounded 6k-source/45k-target work, no NxM array."""
    def __init__(self, points, *, max_source=6000, max_target=45000):
        self.points = bounded_voxels(points, .10, 600000)
        if len(self.points) < 150:
            raise ValueError('Saved map has too few finite localization points')
        self.tree = cKDTree(self.points)
        self.max_source, self.max_target = int(max_source), int(max_target)
        self.center, self.target, self.target_tree = None, None, None

    def _submap(self, center):
        if self.center is None or np.linalg.norm(center-self.center) > 1.5:
            indexes = self.tree.query_ball_point(center, 16.)
            if len(indexes) < 150:
                raise ValueError('Too few saved map points near the initial pose')
            indexes = np.asarray(indexes, dtype=int)
            if len(indexes) > self.max_target:
                indexes = indexes[np.linspace(0, len(indexes)-1, self.max_target, dtype=int)]
            self.target = self.points[indexes]
            self.target_tree = cKDTree(self.target)
            self.center = center.copy()
        return self.target, self.target_tree

    def align(self, world_points, guess, world_body, *, tracking=False, deadline_sec=1.2):
        started = time.monotonic()
        guess, world_body = checked_transform(guess), checked_transform(world_body)
        result = Match(False, guess, 'registration not completed')
        try:
            source = np.asarray(world_points, dtype=float)[:, :3]
            distance = np.linalg.norm(source-world_body[:3, 3], axis=1)
            source = source[np.isfinite(source).all(axis=1) & (distance > .45) & (distance < 14.)]
            source = bounded_voxels(source, .10, self.max_source)
            result.source_count = len(source)
            if len(source) < 150:
                raise ValueError('Too few current scan points')
            center = (guess @ world_body)[:3, 3]
            target, tree = self._submap(center)
            result.target_count = len(target)
            value = guess.copy()
            stages = ((.25, .65, 12), (.13, .30, 10), (.10, .18, 8))
            if tracking:
                stages = ((.15, .30, 10), (.10, .18, 8))
            for voxel, correspondence, iterations in stages:
                stage_source = bounded_voxels(source, voxel, self.max_source)
                for _ in range(iterations):
                    if time.monotonic()-started > deadline_sec:
                        raise ValueError('Registration deadline exceeded')
                    mapped = apply_transform(stage_source, value)
                    distances, indexes = tree.query(mapped, k=1, workers=1)
                    mask = distances < correspondence
                    if mask.sum() < 100 or mask.mean() < .25:
                        raise ValueError('Insufficient scan/map overlap')
                    # Trim the furthest fifth; dynamic returns cannot dominate.
                    threshold = min(correspondence, float(np.quantile(distances[mask], .80)))
                    keep = mask & (distances <= threshold)
                    if keep.sum() < 80:
                        raise ValueError('Insufficient robust correspondences')
                    step = rigid_fit(mapped[keep], target[indexes[keep]])
                    value = step @ value
                    displacement, angle = transform_difference(np.eye(4), step, center)
                    if displacement < .0005 and angle < .0005:
                        break
            mapped = apply_transform(source, value)
            distances, indexes = tree.query(mapped, k=1, workers=1)
            keep = distances < .18
            result.matrix = checked_transform(value)
            result.fitness = float(keep.mean())
            result.correspondences = int(keep.sum())
            result.rmse = float(np.sqrt(np.mean(distances[keep]**2))) if keep.any() else math.inf
            if result.fitness < .55 or result.correspondences < 150 or result.rmse > .10:
                raise ValueError('Registration overlap or residual failed quality limits')
            moved, angle = transform_difference(guess, value, world_body[:3, 3])
            if moved > (.20 if tracking else .85) or angle > math.radians(6 if tracking else 20):
                raise ValueError('Registration correction exceeds seeded pose limits')
            # Compute point-to-plane information only as an observability test.
            # P2P covariance alone incorrectly appears confident on a flat wall.
            matched = target[indexes[keep]][::max(1, int(keep.sum())//1800)]
            nn_distance, neighbors = tree.query(matched, k=16, workers=1)
            neighborhoods = target[neighbors]
            centered = neighborhoods-neighborhoods.mean(axis=1, keepdims=True)
            covariance = np.einsum('nki,nkj->nij', centered, centered)/16.
            eigenvalues, axes = np.linalg.eigh(covariance)
            planar = ((nn_distance[:, -1] < .9) & (eigenvalues[:, 1] > 1e-5)
                      & (eigenvalues[:, 0] < .25*eigenvalues[:, 1]))
            normals = axes[planar, :, 0]
            locations = matched[planar]-center
            if len(normals) < 100:
                raise ValueError('Insufficient stable map surfaces for localization')
            jacobian = np.column_stack((normals, np.cross(locations, normals)))
            information = jacobian.T @ jacobian/len(jacobian)
            spectrum = np.linalg.eigvalsh(information)
            result.condition_ratio = float(spectrum[0]/max(spectrum[-1], 1e-12))
            if result.condition_ratio < 1e-5:
                raise ValueError('Map geometry is underconstrained; use a corner/landmark seed')
            residual_variance = max(result.rmse**2, .02**2)
            covariance = np.linalg.inv(information*len(jacobian))*residual_variance
            result.position_std_m = float(np.sqrt(np.max(np.diag(covariance)[:3])))
            result.rotation_std_rad = float(np.sqrt(np.max(np.diag(covariance)[3:])))
            if result.position_std_m > .08 or result.rotation_std_rad > math.radians(3):
                raise ValueError('Registration uncertainty exceeds localization limits')
            if time.monotonic()-started > deadline_sec:
                raise ValueError('Registration deadline exceeded')
            result.accepted, result.reason = True, 'accepted trimmed ICP with observable geometry'
        except (ValueError, np.linalg.LinAlgError) as exc:
            result.reason = str(exc)
        return result


@dataclass
class AlignmentTracker:
    """Confirmation and generation state independent of ROS and robot control."""
    seed: np.ndarray | None = None
    matrix: np.ndarray | None = None
    session: str | None = None
    generation: int = 0
    locked: bool = False
    valid: bool = False
    reason: str = 'Select a floor and set the initial robot pose'
    accepted_at: float = -math.inf
    confirmations: deque = field(default_factory=lambda: deque(maxlen=3))

    def set_session(self, value):
        if value != self.session:
            self.session = value
            self.seed = self.matrix = None
            self.valid = False
            self.generation += 1
            self.confirmations.clear()
            self.reason = 'New LIO session; set initial pose in saved map'

    def set_seed(self, value):
        if self.locked:
            raise ValueError('Stop the mission before changing initial pose')
        self.seed, self.matrix = checked_transform(value), None
        self.valid, self.accepted_at = False, -math.inf
        self.confirmations.clear()
        self.generation += 1
        self.reason = 'Confirming the selected floor and initial pose with three scans'

    def accept(self, result, now, body_position):
        if not result.accepted:
            self.valid = False
            self.confirmations.clear()
            self.reason = result.reason
            return False
        if self.seed is None:
            self.reason = 'Explicit initial pose is required'
            return False
        if self.matrix is not None and self.locked:
            distance, angle = transform_difference(self.matrix, result.matrix, body_position)
            if distance > .10 or angle > math.radians(3):
                self.valid = False
                self.reason = 'Frozen map alignment no longer agrees with current scan'
                self.confirmations.clear()
                return False
            if not self.valid:
                self.confirmations.append(result.matrix.copy())
                if len(self.confirmations) < 3:
                    self.reason = 'Reconfirming frozen alignment: %d/3 scans' % len(self.confirmations)
                    return False
            self.valid, self.accepted_at, self.reason = True, now, 'ready; alignment frozen for mission'
            return True
        if self.confirmations:
            distance, angle = transform_difference(self.confirmations[-1], result.matrix, body_position)
            if distance > .06 or angle > math.radians(2):
                self.confirmations.clear()
        self.confirmations.append(result.matrix.copy())
        self.valid = False
        if len(self.confirmations) < 3:
            self.reason = 'Confirming localization: %d/3 scans' % len(self.confirmations)
            return False
        if self.matrix is None or transform_difference(self.matrix, result.matrix, body_position)[0] > .001 or transform_difference(self.matrix, result.matrix)[1] > .001:
            self.matrix = result.matrix.copy()
            self.generation += 1
        self.seed = self.matrix.copy()
        self.valid, self.accepted_at, self.reason = True, now, 'ready'
        return True

    def current(self, now, *, cloud_age, odom_age, live_valid):
        fresh = (live_valid and 0 <= now-self.accepted_at <= 1.8
                 and -.10 <= cloud_age <= .55 and -.10 <= odom_age <= .30)
        if self.valid and not fresh:
            self.valid = False
            self.confirmations.clear()
            self.reason = 'Saved-map localization audit or live sensor data is stale'
        return bool(self.valid and self.matrix is not None and fresh)


def main(args=None):
    """Read-only map localization; this node has no velocity/arm publisher."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Bool, String
    from tf2_msgs.msg import TFMessage
    from display_core import decode_cloud
    from .patrol_map import PatrolMap
    from .configuration import robot_config
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--config', default='/project-config/local/robot.yaml')
    options, ros_args = parser.parse_known_args(args)
    archive = PatrolMap(Path(options.map))
    cfg = robot_config(options.config)
    mapping = yaml.safe_load(Path(cfg['fastlio_config_file']).read_text())['/**']['ros__parameters']['mapping']
    validate_calibration(archive.metadata,
        imu_from_lidar(mapping['extrinsic_T'], mapping['extrinsic_R']),
        load_mount(cfg['body_from_lidar_file']))
    rclpy.init(args=ros_args)

    class Localizer(Node):
        def __init__(self):
            super().__init__('louti_patrol_localizer')
            self.tracker = AlignmentTracker()
            self.matcher = ICPMatcher(archive.cloud)
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bounded_map_icp')
            self.future, self.job = None, None
            self.pending = None
            self.body, self.body_stamp, self.body_rx = None, 0., -math.inf
            self.cloud_stamp, self.cloud_rx = 0., -math.inf
            self.live_valid, self.live_valid_rx = False, -math.inf
            self.armed, self.mission_active = False, False
            self.last_schedule, self.latest_match = -math.inf, None
            self.selected_floor = None
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.valid_pub = self.create_publisher(Bool, '/louti/patrol/localization_valid', 10)
            self.status_pub = self.create_publisher(String, '/louti/patrol/localization_status', 10)
            self.alignment_pub = self.create_publisher(TransformStamped, '/louti/patrol/alignment', latched)
            self.tf_pub = self.create_publisher(TFMessage, '/louti/patrol/tf', latched)
            self.create_subscription(String, '/louti/session_id', self.on_session, latched)
            self.create_subscription(Odometry, '/louti/body_odom', self.on_body, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.on_cloud,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
            self.create_subscription(Bool, '/louti/localization_valid', self.on_live_valid, 10)
            self.create_subscription(Bool, '/louti/armed', self.on_armed, 10)
            self.create_subscription(Bool, '/louti/patrol/mission_active', self.on_mission, latched)
            self.create_subscription(PoseWithCovarianceStamped, '/louti/patrol/initialpose_map', self.on_seed, 10)
            self.create_timer(.10, self.tick)

        def ros_seconds(self):
            return self.get_clock().now().nanoseconds*1e-9

        @staticmethod
        def seconds(stamp):
            return stamp.sec+stamp.nanosec*1e-9

        def on_session(self, msg):
            if msg.data != self.tracker.session:
                self.tracker.set_session(msg.data)
                self.pending, self.body = None, None
                self.latest_match = None

        def on_body(self, msg):
            if msg.header.frame_id != WORLD_FRAME:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            try:
                self.body = transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                self.body_stamp, self.body_rx = self.seconds(msg.header.stamp), time.monotonic()
            except ValueError:
                self.body = None

        def on_cloud(self, raw):
            try:
                self.cloud_stamp, self.cloud_rx = cloud_header(raw), time.monotonic()
                self.pending = (raw, self.cloud_rx)
            except ValueError as exc:
                self.pending = None
                self.cloud_stamp = 0.
                self.tracker.valid, self.tracker.reason = False, str(exc)

        def on_live_valid(self, msg):
            self.live_valid, self.live_valid_rx = bool(msg.data), time.monotonic()

        def on_armed(self, msg):
            self.armed = bool(msg.data)
            self.tracker.locked = self.armed or self.mission_active

        def on_mission(self, msg):
            self.mission_active = bool(msg.data)
            self.tracker.locked = self.armed or self.mission_active

        def on_seed(self, msg):
            try:
                if msg.header.frame_id != MAP_FRAME:
                    raise ValueError('Initial pose must be converted to louti_map body coordinates')
                if (self.tracker.session is None or self.body is None or not self.live_valid
                        or not -.1 <= self.ros_seconds()-self.body_stamp <= .3):
                    raise ValueError('Wait for fresh live LIO before setting initial pose')
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                seed, floor = seed_alignment(transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w]),
                    self.body, archive.floors, archive.body_height)
                self.tracker.set_seed(seed)
                self.selected_floor = floor
                self.pending = None
            except ValueError as exc:
                self.get_logger().warning(str(exc))

        def tick(self):
            now, ros_now = time.monotonic(), self.ros_seconds()
            if self.future is not None and self.future.done():
                try:
                    result = self.future.result()
                    generation, session, submitted, body = self.job
                    if generation == self.tracker.generation and session == self.tracker.session:
                        self.latest_match = result
                        if now-submitted > 1.5:
                            result.accepted, result.reason = False, 'Registration result arrived too late'
                        self.tracker.accept(result, now, body[:3, 3])
                except Exception as exc:
                    self.tracker.valid = False
                    self.tracker.reason = 'Registration failed: '+str(exc)
                self.future, self.job = None, None
            # Deserialize only the newest packet at 2 Hz; no per-point callback work.
            if (self.future is None and self.pending is not None and self.body is not None
                    and self.tracker.seed is not None and now-self.last_schedule >= .5):
                raw, received = self.pending
                self.pending = None
                try:
                    cloud = deserialize_message(raw, PointCloud2)
                    source_stamp = self.seconds(cloud.header.stamp)
                    if cloud.header.frame_id != WORLD_FRAME or not -.10 <= ros_now-source_stamp <= .55:
                        raise ValueError('Current scan is stale or has an unexpected frame')
                    if not -.10 <= ros_now-self.body_stamp <= .30:
                        raise ValueError('Current body odometry is stale')
                    points = decode_cloud(cloud)
                    guess = self.tracker.matrix if self.tracker.matrix is not None else self.tracker.seed
                    self.job = (self.tracker.generation, self.tracker.session, now, self.body.copy())
                    self.future = self.worker.submit(self.matcher.align, points, guess.copy(), self.body.copy(),
                        tracking=self.tracker.matrix is not None)
                    self.last_schedule = now
                except (ValueError, TypeError) as exc:
                    self.tracker.valid = False
                    self.tracker.reason = str(exc)
            live = self.live_valid and now-self.live_valid_rx < .5
            cloud_age, odom_age = ros_now-self.cloud_stamp, ros_now-self.body_stamp
            valid = self.tracker.current(now, cloud_age=cloud_age, odom_age=odom_age, live_valid=live)
            self.valid_pub.publish(Bool(data=valid))
            reason = self.tracker.reason
            if self.tracker.valid and not valid:
                reason = 'Saved-map localization audit or live sensor data is stale'
            match = self.latest_match
            def finite(value):
                return float(value) if value is not None and math.isfinite(value) else None
            self.status_pub.publish(String(data=json.dumps({
                'valid': valid, 'reason': reason, 'map_id': archive.map_id,
                'session_id': self.tracker.session, 'locked': self.tracker.locked,
                'alignment_generation': self.tracker.generation, 'seed_floor': self.selected_floor,
                'generation': self.tracker.generation,
                'cloud_age_sec': finite(cloud_age), 'odom_age_sec': finite(odom_age),
                'registration_age_sec': finite(now-self.tracker.accepted_at),
                'method': 'seeded full-SE3 trimmed ICP',
                'calibration_verified': True,
                'fitness': finite(match.fitness) if match else None,
                'rmse_m': finite(match.rmse) if match else None,
                'condition_ratio': finite(match.condition_ratio) if match else None,
                'position_std_m': finite(match.position_std_m) if match else None,
                'rotation_std_rad': finite(match.rotation_std_rad) if match else None,
            }, allow_nan=False)))
            if self.tracker.matrix is not None:
                value = self.tracker.matrix
                message = TransformStamped()
                message.header.frame_id, message.child_frame_id = MAP_FRAME, WORLD_FRAME
                message.header.stamp = self.get_clock().now().to_msg()
                p, q = message.transform.translation, message.transform.rotation
                p.x, p.y, p.z = map(float, value[:3, 3])
                q.x, q.y, q.z, q.w = map(float, matrix_quaternion(value[:3, :3]))
                self.alignment_pub.publish(message)
                # The alignment is constant while a prepared mission exists.
                # A zero-stamp visual link also precedes old saved-map objects.
                message.header.stamp.sec = message.header.stamp.nanosec = 0
                self.tf_pub.publish(TFMessage(transforms=[message]))

    node = Localizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.valid_pub.publish(Bool(data=False))
        node.worker.shutdown(wait=False, cancel_futures=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
