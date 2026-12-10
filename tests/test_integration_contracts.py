"""Exercise the FAST-LIO/adapter boundary without a ROS installation or motors."""
import importlib.util
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.body_settling import BodySettling


def xyz():
    return SimpleNamespace(x=0., y=0., z=0.)


class Odometry:
    def __init__(self):
        self.header = SimpleNamespace(stamp=SimpleNamespace(sec=100, nanosec=0), frame_id='louti_world')
        self.child_frame_id = 'louti_imu'
        self.pose = SimpleNamespace(pose=SimpleNamespace(position=xyz(),
            orientation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
        self.twist = SimpleNamespace(twist=SimpleNamespace(linear=xyz(), angular=xyz()))


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def adapter_class():
    """Only substitute the ROS transport; callback and frame algebra are real."""
    names = ('rclpy', 'rclpy.node', 'rclpy.qos', 'nav_msgs', 'nav_msgs.msg',
             'sensor_msgs', 'sensor_msgs.msg', 'std_msgs', 'std_msgs.msg')
    modules = {name: ModuleType(name) for name in names}
    modules['rclpy.node'].Node = object
    modules['rclpy.qos'].QoSProfile = object
    modules['rclpy.qos'].DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=1)
    modules['rclpy.qos'].qos_profile_sensor_data = object()
    modules['nav_msgs.msg'].Odometry = Odometry
    modules['sensor_msgs.msg'].PointCloud2 = object
    modules['std_msgs.msg'].Bool = SimpleNamespace
    modules['std_msgs.msg'].String = SimpleNamespace
    path = ROOT / 'src/louti_bringup/louti_bringup/body_adapter.py'
    spec = importlib.util.spec_from_file_location('louti_bringup._adapter_contract_test', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module.BodyAdapter


class LioBodyBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter_type = adapter_class()

    def setUp(self):
        self.adapter = self.adapter_type.__new__(self.adapter_type)
        self.adapter.mount = np.eye(4)
        self.adapter.mount[:3, 3] = [.2, 0., .15]
        self.adapter.il = np.eye(4)
        self.adapter.il[:3, 3] = [-.011, -.02329, .04412]
        self.adapter.timeout = .3
        self.adapter.last_stamp = None
        self.adapter.last_pose = None
        self.adapter.last_rx = 0.
        self.adapter.fault = None
        self.adapter.good = 0
        self.adapter.settling = BodySettling()
        self.adapter.settling.ready = True  # Existing frame/geometry checks exercise live behavior.
        self.adapter.settling.ever_ready = True
        self.adapter.clock_valid = True
        self.adapter.clock_rx = time.monotonic()
        self.adapter.body_pub = Publisher()
        self.adapter.sensor_pub = Publisher()
        self.adapter.cloud_pub = Publisher()
        self.adapter.valid_pub = Publisher()
        self.errors = []
        self.adapter.get_logger = lambda: SimpleNamespace(error=self.errors.append, info=lambda _: None)
        self.adapter.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000))

    def test_patched_lio_pose_reaches_planner_with_mount_applied_once(self):
        message = Odometry()
        message.pose.pose.position.x = 2.
        self.adapter.odom(message)
        self.assertIsNone(self.adapter.fault, self.errors)
        self.assertEqual(len(self.adapter.body_pub.messages), 1)
        body = self.adapter.body_pub.messages[0]
        sensor = self.adapter.sensor_pub.messages[0]
        self.assertEqual((body.header.frame_id, body.child_frame_id), ('louti_world', 'louti_base'))
        self.assertEqual((sensor.header.frame_id, sensor.child_frame_id), ('louti_world', 'louti_lidar'))
        np.testing.assert_allclose([body.pose.pose.position.x, body.pose.pose.position.y, body.pose.pose.position.z],
                                   [1.789, -.02329, -.10588], atol=1e-12)
        np.testing.assert_allclose([sensor.pose.pose.position.x, sensor.pose.pose.position.y, sensor.pose.pose.position.z],
                                   [1.989, -.02329, .04412], atol=1e-12)

    def test_patched_lio_world_cloud_is_not_transformed_again(self):
        cloud = SimpleNamespace(header=SimpleNamespace(frame_id='louti_world'),
                                width=1, height=1, data=b'unchanged registered points')
        self.adapter.cloud(cloud)
        self.assertEqual(len(self.adapter.cloud_pub.messages), 1)
        self.assertEqual(self.adapter.cloud_pub.messages[0].header.frame_id, 'louti_world')
        self.assertEqual(self.adapter.cloud_pub.messages[0].data, b'unchanged registered points')

    def test_unpatched_or_unrelated_world_fails_before_publishing_pose(self):
        message = Odometry()
        message.header.frame_id, message.child_frame_id = 'camera_init', 'body'
        self.adapter.odom(message)
        self.assertIsNotNone(self.adapter.fault)
        self.assertEqual(self.adapter.body_pub.messages, [])
        self.assertEqual(self.adapter.sensor_pub.messages, [])

    def test_stale_pose_immediately_invalidates_without_destroying_session(self):
        message = Odometry()
        message.header.stamp.sec = 99
        self.adapter.odom(message)
        self.assertIsNone(self.adapter.fault)
        self.assertFalse(self.adapter.settling.ready)
        self.assertFalse(self.adapter.valid_pub.messages[-1].data)
        self.adapter.odom(Odometry())
        self.assertEqual(self.adapter.body_pub.messages, [])

    def test_startup_stale_pose_is_dropped_without_publishing_or_fault(self):
        self.adapter.settling = BodySettling()
        message = Odometry()
        message.header.stamp.sec = 99
        self.adapter.odom(message)
        self.assertIsNone(self.adapter.fault)
        self.assertEqual(self.adapter.body_pub.messages, [])
        self.adapter.odom(Odometry())
        self.assertIsNone(self.adapter.fault)
        self.assertEqual(self.adapter.good, 1)
        self.assertEqual(self.adapter.body_pub.messages, [])

    def test_invalid_pose_remains_fault_during_startup(self):
        self.adapter.settling = BodySettling()
        message = Odometry()
        message.pose.pose.orientation.w = float('nan')
        self.adapter.odom(message)
        self.assertIsNotNone(self.adapter.fault)

    def test_real_discontinuity_remains_fault_during_startup(self):
        self.adapter.settling = BodySettling()
        self.adapter.odom(Odometry())
        message = Odometry()
        message.header.stamp.nanosec = 100_000_000
        message.pose.pose.position.x = 1.
        self.adapter.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_100_000_000))
        self.adapter.odom(message)
        self.assertEqual(self.adapter.fault, 'LIO position discontinuity')
        self.assertEqual(self.adapter.body_pub.messages, [])

    def test_stale_gap_preserves_pose_evidence_and_detects_real_jump(self):
        self.adapter.settling = BodySettling()
        for ros, source, x in ((100., 99.8, 0.), (100.4, 99.9, 100.), (100.45, 100.35, 2.)):
            self.adapter.get_clock = lambda ros=ros: SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=round(ros * 1e9)))
            self.adapter.clock_rx = ros
            message = Odometry()
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(round(source * 1e9), 10**9)
            message.pose.pose.position.x = x
            with patch('time.monotonic', return_value=ros):
                self.adapter.odom(message)
            if source < 100.:
                self.assertIsNone(self.adapter.fault, self.errors)
        self.assertEqual(self.adapter.fault, 'LIO position discontinuity')
        self.assertEqual(self.adapter.body_pub.messages, [])

    def test_fresh_startup_publishes_only_after_full_settling(self):
        self.adapter.settling = BodySettling()
        for i in range(21):
            dt = i * .05
            self.adapter.get_clock = lambda dt=dt: SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=round((100. + dt) * 1e9)))
            self.adapter.clock_rx = 100. + dt
            message = Odometry()
            stamp_ns = round((100. + dt - .1) * 1e9)
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, 10**9)
            with patch('time.monotonic', return_value=100. + dt):
                self.adapter.odom(message)
            self.assertIsNone(self.adapter.fault, self.errors)
            self.assertEqual(len(self.adapter.body_pub.messages), 1 if i == 20 else 0)
        self.assertEqual(self.adapter.body_pub.messages[0].header.stamp, message.header.stamp)


if __name__ == '__main__':
    unittest.main()
