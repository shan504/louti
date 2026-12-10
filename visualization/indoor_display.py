#!/usr/bin/env python3
"""Read-only diagnostic display: raw LIO poses and bounded measured world points."""
import copy
from array import array
import json
from pathlib import Path
import time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import serialize_message, deserialize_message
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, ColorRGBA, String
from visualization_msgs.msg import Marker
from tf2_msgs.msg import TFMessage
from louti_bringup.geometry import load_mount, imu_from_lidar, transform, body_pose, matrix_quaternion
from display_core import RollingCloud, decode_cloud, read_mesh
from ground_reference import GroundReference

WORLD = 'louti_world'
GROUND = 'louti_ground'
MODEL_FRAME = 'louti_visual_body'
PREFIX = '/louti/visualization/'


class IndoorDisplay(Node):
    def __init__(self, *, node_name='louti_diagnostic_display', clouds=None,
                 input_decode_hz=5., cloud_publish_sec=1., cloud_status=None,
                 ground_state_dir=None, require_map_localization=False, live_cloud=True):
        if not 0 < input_decode_hz <= 10 or not .1 <= cloud_publish_sec <= 60:
            raise ValueError('Display processing and publishing rates must be bounded')
        super().__init__(node_name)
        config = self.declare_parameter('config_file', '/project-config/local/robot.yaml').value
        cfg = yaml.safe_load(Path(config).read_text())
        lio = yaml.safe_load(Path(cfg['fastlio_config_file']).read_text())['/**']['ros__parameters']['mapping']
        self.mount = load_mount(cfg['body_from_lidar_file'])
        self.il = imu_from_lidar(lio['extrinsic_T'], lio['extrinsic_R'])
        self.live_cloud = bool(live_cloud)
        self.clouds = (RollingCloud(max_points=100000) if clouds is None else clouds) if self.live_cloud else None
        self.input_decode_hz, self.cloud_publish_sec = input_decode_hz, cloud_publish_sec
        self.cloud_status = ({'window_seconds': 3., 'max_points': 100000}
                             if cloud_status is None else dict(cloud_status))
        if not self.live_cloud:
            self.cloud_status.update(retention='disabled; saved map supplied separately', max_points=0)
        self.pose, self.odom_rx, self.valid_rx, self.cloud_rx = None, 0., 0., 0.
        self.valid, self.reason = False, 'Waiting for localization health'
        self.cloud_stamp, self.session = None, None
        self.cloud_header = None
        self.pending_cloud = None
        self.require_map_localization = bool(require_map_localization)
        self.map_valid, self.map_valid_rx, self.model_hidden = False, 0., False
        self.ground = GroundReference(ground_state_dir) if ground_state_dir else None
        self.last_mesh_state, self.last_mesh_publish, self.model_subscribers = None, 0., 0
        self.model_pub = self.create_publisher(Marker, PREFIX + 'go2_model',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf_pub = self.create_publisher(TFMessage, PREFIX + 'tf', 2)
        self.ground_pub = self.create_publisher(TFMessage, PREFIX + 'tf_static',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)) if self.ground else None
        self.label_pub = self.create_publisher(Marker, PREFIX + 'label', 2)
        self.cloud_pub = self.create_publisher(PointCloud2, PREFIX + 'dense_cloud', qos_profile_sensor_data) if self.live_cloud else None
        self.status_pub = self.create_publisher(String, PREFIX + 'status', 2)
        vertices, colors = read_mesh(Path(__file__).parent / 'assets/go2/standing.npz')
        self.mesh_vertices = vertices
        self.models = {}
        for valid in (False, True):
            model = Marker()
            model.header.frame_id = MODEL_FRAME
            model.ns, model.id, model.type = 'go2_fixed_standing_diagnostic', 0, Marker.TRIANGLE_LIST
            model.action = Marker.ADD
            model.scale.x = model.scale.y = model.scale.z = 1.
            model.color = ColorRGBA(r=1., g=1., b=1., a=1.)
            model.pose.orientation.w = 1.
            model.frame_locked = True
            model.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in vertices]
            model.colors = ([ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))
                             for r, g, b, a in colors] if valid else
                            [ColorRGBA(r=1., g=.12, b=.08, a=.6) for _ in vertices])
            self.models[valid] = serialize_message(model)
        self.create_subscription(Odometry, '/louti/lio/odometry', self.odom, qos_profile_sensor_data)
        # Keep only the newest serialized cloud. Expensive decoding happens at
        # only at the bounded processing rate, not once for every incoming scan.
        if self.live_cloud:
            self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.cloud,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
        self.create_subscription(Bool, '/louti/localization_valid', self.health, 10)
        self.create_subscription(String, '/louti/localization_status', self.status, 10)
        if self.require_map_localization:
            self.create_subscription(Bool, '/louti/patrol/localization_valid', self.map_health, 10)
        self.create_subscription(String, '/louti/session_id', self.new_session,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(.5, self.draw_model)
        if self.live_cloud:
            self.create_timer(1. / input_decode_hz, self.process_cloud)
            self.create_timer(cloud_publish_sec, self.draw_cloud)
        self.get_logger().info(
            f'Display only: cached fixed mesh + 2 Hz visual TF; live cloud={self.live_cloud}; '
            f'{self.cloud_status}. No control outputs.')

    def new_session(self, msg):
        if self.ground is not None and msg.data != self.session:
            self.ground.set_session(msg.data)
            # Never associate a pre-session body sample with the new origin.
            self.pose, self.odom_rx = None, 0.
            self.pending_cloud = None
            if self.clouds is not None:
                self.clouds.clear()
            self.cloud_stamp, self.cloud_header = None, None
        if self.session is not None and msg.data != self.session:
            deleted = Marker()
            deleted.header.frame_id = WORLD
            deleted.ns, deleted.id = 'go2_fixed_standing_diagnostic', 0
            deleted.action = Marker.DELETE
            self.model_pub.publish(deleted)
            self.last_mesh_state = None
            self.pending_cloud = None
            if self.clouds is not None:
                self.clouds.clear()
            self.pose, self.cloud_stamp, self.cloud_header = None, None, None
            self.valid, self.valid_rx = False, 0.
        self.session = msg.data

    def health(self, msg):
        self.valid, self.valid_rx = msg.data, time.monotonic()

    def map_health(self, msg):
        self.map_valid, self.map_valid_rx = msg.data, time.monotonic()

    def status(self, msg):
        self.reason = msg.data[:256]

    def odom(self, msg):
        if msg.header.frame_id != WORLD or msg.child_frame_id != 'louti_imu':
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            wb = body_pose(transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w]), self.mount, self.il)
            pose = copy.deepcopy(msg.pose.pose)
            pose.position.x, pose.position.y, pose.position.z = map(float, wb[:3, 3])
            quat = matrix_quaternion(wb[:3, :3])
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, quat)
            self.pose, self.odom_rx = pose, time.monotonic()
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            self.get_logger().warning(str(exc))

    def cloud(self, raw):
        if not self.live_cloud:
            return
        self.pending_cloud = (raw, time.monotonic())

    def process_cloud(self):
        pending, self.pending_cloud = self.pending_cloud, None
        if not self.live_cloud or pending is None:
            return
        raw, received = pending
        msg = deserialize_message(raw, PointCloud2)
        if msg.header.frame_id != WORLD:
            return
        try:
            points = decode_cloud(msg)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=5.)
            return
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        if self.cloud_stamp is not None and stamp < self.cloud_stamp:
            self.clouds.clear()
        self.cloud_rx = received
        self.clouds.add(points, self.cloud_rx)
        self.cloud_stamp, self.cloud_header = stamp, copy.deepcopy(msg.header)
        if (self.ground is not None and self.ground.z is None and self.pose is not None
                and time.monotonic() - self.odom_rx < .5):
            p, q = self.pose.position, self.pose.orientation
            self.ground.observe(transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w]),
                                self.mesh_vertices, points)

    def publish_ground(self):
        if self.ground is None or self.ground.z is None:
            return
        ground_tf = TransformStamped()
        ground_tf.header.frame_id = WORLD
        # Zero-stamp constant reference also works for clients treating custom
        # TFMessage topics as dynamic: it precedes every source cloud/path stamp.
        ground_tf.child_frame_id = GROUND
        ground_tf.transform.translation.z = self.ground.z
        ground_tf.transform.rotation.w = 1.
        self.ground_pub.publish(TFMessage(transforms=[ground_tf]))

    def draw_model(self):
        now = time.monotonic()
        fresh = self.pose is not None and now - self.odom_rx < .5
        map_ready = (not self.require_map_localization or
                     (self.map_valid and now - self.map_valid_rx < .6))
        valid = fresh and self.valid and now - self.valid_rx < .5 and map_ready
        stamp = self.get_clock().now().to_msg()
        self.publish_ground()
        if self.pose is not None:
            visual_tf = TransformStamped()
            visual_tf.header.frame_id, visual_tf.header.stamp = WORLD, stamp
            visual_tf.child_frame_id = MODEL_FRAME
            visual_tf.transform.translation.x = self.pose.position.x
            visual_tf.transform.translation.y = self.pose.position.y
            visual_tf.transform.translation.z = self.pose.position.z
            visual_tf.transform.rotation = self.pose.orientation
            self.tf_pub.publish(TFMessage(transforms=[visual_tf]))
            if map_ready:
                self.refresh_mesh(bool(valid), now)
                self.model_hidden = False
            elif not self.model_hidden:
                deleted = Marker()
                deleted.header.frame_id = MODEL_FRAME
                deleted.ns, deleted.id = 'go2_fixed_standing_diagnostic', 0
                deleted.action = Marker.DELETE
                self.model_pub.publish(deleted)
                self.last_mesh_state, self.model_hidden = None, True
        label = Marker()
        label.header.frame_id, label.header.stamp = WORLD, stamp
        label.ns, label.id, label.type = 'diagnostic_status', 0, Marker.TEXT_VIEW_FACING
        label.action, label.scale.z = Marker.ADD, .14
        label.pose.orientation.w = 1.
        if self.pose is not None:
            label.pose.position = copy.deepcopy(self.pose.position)
        label.pose.position.z += .7
        label.color = ColorRGBA(r=1., g=.8 if valid else .15, b=.1, a=1.)
        state = 'LIO HEALTH VALID' if valid else ('NO FRESH RAW ODOM' if not fresh else 'LOCALIZATION INVALID')
        if not map_ready:
            state = 'SAVED MAP LOCALIZATION REQUIRED / MODEL HIDDEN'
        label.text = f'{state}\nDIAGNOSTIC RAW LIO / FIXED STANDING MESH'
        label.lifetime.sec = 2
        self.label_pub.publish(label)
        self.status_pub.publish(String(data=json.dumps({
            'display_only': True, 'navigation_enabled': False,
            'model': 'fixed standing; no joint telemetry',
            'pose': 'raw LIO with actual body<-LiDAR and IMU<-LiDAR transforms',
            'localization_valid': bool(valid), 'localization_status': self.reason,
            'raw_odom_fresh': bool(fresh), 'cloud_fresh': self.live_cloud and now - self.cloud_rx < .5,
            **self.cloud_status, 'points': self.clouds.count if self.clouds is not None else 0,
            'live_cloud_enabled': self.live_cloud,
            'input_decode_max_hz': self.input_decode_hz if self.live_cloud else 0.,
            'cloud_publish_hz': 1. / self.cloud_publish_sec if self.live_cloud else 0., 'model_tf_hz': 2.,
            'display_frame': GROUND if self.ground is not None else WORLD,
            'ground_world_z': self.ground.z if self.ground is not None else None,
            'ground_method': self.ground.method if self.ground is not None else None,
            'frame': WORLD, 'pose_smoothing': False})))

    def refresh_mesh(self, valid, now):
        subscribers = self.model_pub.get_subscription_count()
        if (self.last_mesh_state != valid or subscribers > self.model_subscribers
                or now - self.last_mesh_publish >= 30.):
            self.model_pub.publish(self.models[valid])
            self.last_mesh_state, self.last_mesh_publish = valid, now
        self.model_subscribers = subscribers

    def draw_cloud(self):
        if not self.live_cloud:
            return
        points = self.clouds.snapshot(time.monotonic())
        out = PointCloud2()
        if self.cloud_header is not None:
            out.header = copy.deepcopy(self.cloud_header)
        else:
            out.header.frame_id = WORLD
            out.header.stamp = self.get_clock().now().to_msg()
        out.height, out.width = 1, len(points)
        out.fields = [PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                      for i, name in enumerate(('x', 'y', 'z', 'intensity'))]
        out.point_step, out.row_step, out.is_dense = 16, len(points) * 16, True
        # ROS generated setters accept array('B') directly; avoid validating
        # millions of individual Python integers on every dense-cloud update.
        out.data = array('B', points.astype('<f4', copy=False).tobytes())
        self.cloud_pub.publish(out)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-live-cloud', action='store_true',
                        help='Show model and TF without subscribing to or accumulating live point clouds')
    options, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = IndoorDisplay(live_cloud=not options.no_live_cloud)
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
