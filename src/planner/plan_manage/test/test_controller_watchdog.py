"""Exercise the real controller over isolated ROS topics; no Unitree bridge runs."""

import math
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from scan_planner_msgs.msg import Bspline


@pytest.mark.launch_test
def generate_test_description():
    controller = launch_ros.actions.Node(
        package="scan_planner",
        executable="closed_loop_controller",
        namespace="controller_watchdog_test",
        parameters=[{
            "odom_timeout_sec": 0.15,
            "trajectory_timeout_sec": 0.8,
            "trajectory_start_timeout_sec": 0.25,
            "max_control_gap_sec": 0.5,
            "expected_odom_frame": "test_world",
        }],
        output="screen",
    )
    return (
        launch.LaunchDescription([controller, launch_testing.actions.ReadyToTest()]),
        {"controller": controller},
    )


class TestControllerWatchdog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("controller_watchdog_test_driver")
        prefix = "/controller_watchdog_test/"
        cls.odom_pub = cls.node.create_publisher(Odometry, prefix + "body_pose", qos_profile_sensor_data)
        cls.spline_pub = cls.node.create_publisher(Bspline, prefix + "planning/bspline", 10)
        cls.commands = []
        cls.sub = cls.node.create_subscription(Twist, prefix + "cmd_vel", cls.commands.append, 10)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            rclpy.spin_once(cls.node, timeout_sec=0.02)
            if cls.odom_pub.get_subscription_count() and cls.spline_pub.get_subscription_count():
                break
        else:
            raise RuntimeError("Controller subscriptions were not discovered")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def pump(self, duration, odom=True):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if odom:
                msg = Odometry()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.header.frame_id = "test_world"
                msg.pose.pose.orientation.w = 1.0
                self.odom_pub.publish(msg)
            rclpy.spin_once(self.node, timeout_sec=0.01)
            time.sleep(0.005)

    def spline(self):
        msg = Bspline()
        msg.start_time = self.node.get_clock().now().to_msg()
        msg.traj_id = msg.start_time.sec * 1000000000 + msg.start_time.nanosec
        msg.order = 3
        msg.pos_pts = [Point(x=float(i) * 0.2, y=0.0, z=0.0) for i in range(8)]
        msg.knots = [(i - 3) * 0.2 for i in range(12)]
        return msg

    def assert_stopped(self):
        self.assertGreater(len(self.commands), 3)
        for msg in self.commands[-3:]:
            self.assertEqual((msg.linear.x, msg.linear.y, msg.angular.z), (0.0, 0.0, 0.0))

    def start_motion(self):
        self.pump(0.08)
        self.commands.clear()
        msg = self.spline()
        self.spline_pub.publish(msg)
        self.pump(0.15)
        self.assertTrue(any(abs(m.linear.x) > 1e-4 for m in self.commands), "Expected a valid tracking command")
        return msg

    def test_odom_loss_stops_and_recovery_requires_new_trajectory(self):
        self.start_motion()
        self.pump(0.35, odom=False)
        self.assert_stopped()
        self.commands.clear()
        self.pump(0.20)
        self.assert_stopped()
        self.start_motion()

    def test_trajectory_expiry_even_with_fresh_odometry(self):
        self.start_motion()
        self.pump(1.0)
        self.assert_stopped()

    def test_invalid_spline_fails_closed_and_does_not_crash(self):
        self.start_motion()
        bad = self.spline()
        bad.knots = [0.0]  # previously passed the empty-array guard
        self.spline_pub.publish(bad)
        self.pump(0.15)
        self.assert_stopped()
        self.start_motion()  # the process remains usable
        bad = self.spline()
        bad.pos_pts[0].x = math.nan
        self.spline_pub.publish(bad)
        self.pump(0.15)
        self.assert_stopped()

    def test_stale_and_reordered_splines_are_rejected(self):
        previous = self.start_motion()
        newer = self.spline()
        self.spline_pub.publish(newer)
        self.pump(0.03)
        self.spline_pub.publish(previous)
        self.pump(0.15)
        self.assert_stopped()
        old = self.spline()
        old.start_time.sec -= 2
        self.spline_pub.publish(old)
        self.pump(0.15)
        self.assert_stopped()

    def test_invalid_odom_stops(self):
        self.start_motion()
        bad = Odometry()
        bad.header.stamp = self.node.get_clock().now().to_msg()
        bad.header.frame_id = "test_world"
        bad.pose.pose.orientation.w = 1.0
        bad.pose.pose.position.x = math.nan
        self.odom_pub.publish(bad)
        self.pump(0.1, odom=False)
        self.assert_stopped()

    def test_stationary_hold_stops_immediately_with_exact_zero(self):
        self.start_motion()
        hold = self.spline()
        # Deliberately non-binary-exact coordinates and a long nominal duration.
        # This must mean stop even before duration expires, not chase the point.
        hold.pos_pts = [Point(x=0.6, y=0.0, z=1.0) for _ in range(8)]
        hold.knots = [float(i - 3) for i in range(12)]
        self.spline_pub.publish(hold)
        self.pump(0.20)
        self.assert_stopped()
        self.pump(0.20)
        self.assert_stopped()
