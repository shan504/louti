"""Convert gravity-aligned LIO IMU pose to actual Go2 body pose."""
import copy
import math
import time
import uuid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String
from .geometry import load_mount, imu_from_lidar, transform, body_pose, matrix_quaternion
from .body_settling import BodySettling


class BodyAdapter(Node):
    def __init__(self):
        super().__init__('louti_body_adapter')
        def param(name, value):
            return self.declare_parameter(name, value).value
        self.mount = load_mount(param('body_from_lidar_file', ''))
        self.il = imu_from_lidar(param('imu_from_lidar_translation', [0.,0.,0.]),
                                 param('imu_from_lidar_rotation', [1.,0.,0.,0.,1.,0.,0.,0.,1.]))
        self.timeout = param('odom_timeout_sec', .3)
        self.settling = BodySettling(max_age=self.timeout,
            settle_seconds=param('startup_settle_sec', 1.0),
            min_samples=param('startup_min_samples', 20),
            startup_timeout=param('startup_timeout_sec', 15.0))
        self.last_stamp = None
        self.last_pose = None
        self.last_rx = 0.
        self.clock_rx = 0.
        self.clock_valid = False
        self.fault = None
        self.good = 0
        self.body_pub = self.create_publisher(Odometry, '/louti/body_odom', 20)
        self.sensor_pub = self.create_publisher(Odometry, '/louti/sensor_odom', 20)
        self.cloud_pub = self.create_publisher(PointCloud2, '/louti/lio/cloud_world', qos_profile_sensor_data)
        self.valid_pub = self.create_publisher(Bool, '/louti/localization_valid', 10)
        self.status_pub = self.create_publisher(String, '/louti/localization_status', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.session_pub = self.create_publisher(String, '/louti/session_id', latched)
        self.session_id = str(uuid.uuid4())
        self.session_pub.publish(String(data=self.session_id))
        self.create_subscription(Odometry, '/louti/lio/odometry', self.odom, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.cloud, qos_profile_sensor_data)
        self.create_subscription(Bool, '/louti/sensor_clock_valid', self.clock, 10)
        self.create_timer(.1, self.health)
        self.last_health_reason = ''
        self.get_logger().info(f'BODY_STARTUP_SETTLING enabled; odometry source/receipt age limit={self.timeout:.3f}s; source timestamps unchanged')

    def fail(self, reason):
        if self.fault is None:
            self.fault = reason
            self.valid_pub.publish(Bool(data=False))
            self.get_logger().error(reason + '; restart mapping and record a new route')

    def clock(self, msg):
        self.clock_rx = time.monotonic()
        self.clock_valid = msg.data
        if not msg.data:
            self.settling.healthy(self.get_clock().now().nanoseconds * 1e-9, self.clock_rx, False)
            self.good = self.settling.good
            self.valid_pub.publish(Bool(data=False))
            if self.settling.fault:
                self.fail(self.settling.fault)

    def odom(self, msg):
        if self.fault:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        receipt = time.monotonic()
        if msg.header.frame_id != 'louti_world' or msg.child_frame_id != 'louti_imu':
            return self.fail('Unexpected LIO coordinate frames')
        if not 0 <= msg.header.stamp.nanosec < 1_000_000_000 or stamp <= 0:
            return self.fail('Invalid LIO timestamp')
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            wi = transform([p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
            wb = body_pose(wi, self.mount, self.il)
            previous_generation = self.settling.generation
            was_ready = self.settling.ready
            accepted = self.settling.observe(stamp, now, receipt,
                self.clock_valid and 0 <= receipt-self.clock_rx < .5)
            if self.settling.generation != previous_generation:
                self.good = 0
                self.valid_pub.publish(Bool(data=False))
            if self.settling.fault:
                return self.fail(self.settling.fault)
            if not accepted:
                return
            if self.last_pose is not None:
                dt = stamp-self.last_stamp
                if np.linalg.norm(wb[:3,3]-self.last_pose[:3,3]) > .10+2.*dt:
                    return self.fail('LIO position discontinuity')
                relative = self.last_pose[:3,:3].T @ wb[:3,:3]
                angle = math.acos(np.clip((np.trace(relative)-1)/2, -1., 1.))
                if angle > .15+3.*dt:
                    return self.fail('LIO orientation discontinuity')
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            return self.fail(str(exc))
        self.good = self.settling.good
        if not self.settling.ready:
            self.last_stamp, self.last_pose, self.last_rx = stamp, wb, receipt
            return
        if not was_ready:
            self.get_logger().info('Body odometry settled; localization source timestamps remain unchanged')
        out = Odometry()
        out.header = copy.deepcopy(msg.header)
        out.header.frame_id = 'louti_world'
        out.child_frame_id = 'louti_base'
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = map(float, wb[:3,3])
        quat = matrix_quaternion(wb[:3,:3])
        out.pose.pose.orientation.x, out.pose.pose.orientation.y, out.pose.pose.orientation.z, out.pose.pose.orientation.w = map(float, quat)
        # Planner uses linear twist as WORLD velocity. Compute in its pose frame;
        # the upstream LIO twist is expressed in the IMU frame.
        if (self.last_pose is not None and 0 < stamp-self.last_stamp <= self.timeout and
                0 <= receipt-self.last_rx <= self.timeout and
                self.settling.generation == previous_generation):
            velocity = (wb[:3,3]-self.last_pose[:3,3])/(stamp-self.last_stamp)
            out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.linear.z = map(float, velocity)
        self.body_pub.publish(out)
        sensor = Odometry()
        sensor.header = copy.deepcopy(out.header)
        sensor.child_frame_id = 'louti_lidar'
        wl = wi @ self.il
        sensor.pose.pose.position.x, sensor.pose.pose.position.y, sensor.pose.pose.position.z = map(float, wl[:3,3])
        quat = matrix_quaternion(wl[:3,:3])
        sensor.pose.pose.orientation.x, sensor.pose.pose.orientation.y, sensor.pose.pose.orientation.z, sensor.pose.pose.orientation.w = map(float, quat)
        self.sensor_pub.publish(sensor)
        self.last_stamp, self.last_pose, self.last_rx = stamp, wb, receipt

    def cloud(self, msg):
        if self.fault or msg.header.frame_id != 'louti_world' or msg.width*msg.height == 0:
            return
        # No second spatial transform: upstream gravity alignment applies to
        # BOTH world cloud and IMU odometry. Only rename the isolated world.
        msg.header.frame_id = 'louti_world'
        self.cloud_pub.publish(msg)

    def health(self):
        now = time.monotonic()
        generation = self.settling.generation
        valid = self.settling.healthy(self.get_clock().now().nanoseconds * 1e-9, now,
            self.clock_valid and 0 <= now-self.clock_rx < .5)
        if self.settling.generation != generation:
            self.good = 0
        if self.settling.fault:
            self.fail(self.settling.fault)
        valid = valid and not self.fault
        reason = self.fault or ('ready' if valid else self.settling.reason)
        if reason != self.last_health_reason:
            if self.settling.ever_ready and not valid:
                self.get_logger().warning(reason)
            self.last_health_reason = reason
        self.valid_pub.publish(Bool(data=bool(valid)))
        self.status_pub.publish(String(data=reason))


def main(args=None):
    rclpy.init(args=args)
    node = BodyAdapter()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
