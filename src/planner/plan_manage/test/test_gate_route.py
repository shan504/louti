"""Synthetic route execution test. No sensor, SDK, actuator bridge or robot is used."""

import os
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import rclpy
import yaml
import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from scan_planner_msgs.msg import Bspline
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker


@pytest.mark.launch_test
def generate_test_description():
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'planner.yaml')
    with open(path, encoding='utf-8') as stream:
        params = yaml.safe_load(stream)['scan_planner_node']['ros__parameters']
    params.update({
        'fsm.navi_mode': 2,
        'fsm.waypoints': [0.3, 0.0, 0.7, 0.6, 0.0, 1.0],
        'fsm.waypoint_tolerance': 0.12,
        'fsm.odom_timeout_sec': 0.3,
        'manager.min_plan_distance': 0.02,
        'manager.max_vel': 0.2,
        'manager.max_acc': 0.3,
        'manager.feasibility_tolerance': 0.0,
        'optimization.max_vel': 0.2,
        'optimization.max_acc': 0.3,
        'optimization.vel_tolerance': 0.0,
        'optimization.acc_tolerance': 0.0,
        'require_execution_enabled': True,
        'execution_enabled_timeout_sec': 0.3,
        'grid_map.resolution': 0.1,
        'grid_map.frame_id': 'gate_test_world',
        'grid_map.sliding_map_size_x': 4.0,
        'grid_map.sliding_map_size_y': 4.0,
        'grid_map.sliding_map_size_z': 3.0,
        'grid_map.local_update_range_x': 2.0,
        'grid_map.local_update_range_y': 2.0,
        'grid_map.local_update_range_z': 1.5,
    })
    planner = launch_ros.actions.Node(
        package='scan_planner', executable='scan_planner_node',
        name='scan_planner_node', namespace='gate_route_test',
        parameters=[params], output='screen')
    controller = launch_ros.actions.Node(
        package='scan_planner', executable='closed_loop_controller',
        namespace='gate_route_test', parameters=[{
            'require_execution_enabled': True,
            'execution_enabled_timeout_sec': 0.3,
            'odom_timeout_sec': 0.3,
            'max_control_gap_sec': 0.5,
            'finish_dist': 0.08,
            'max_vx': 0.2,
            'max_vy': 0.1,
            'expected_odom_frame': 'gate_test_world',
        }], output='screen')
    boundary_params = dict(params)
    boundary_params.update({
        'fsm.waypoints': [0.25, 0.0, 0.4],
        'fsm.planning_horizon': 2.0,
        'manager.planning_horizon': 2.0,
    })
    boundary_planner = launch_ros.actions.Node(
        package='scan_planner', executable='scan_planner_node',
        name='scan_planner_node', namespace='target_boundary_test',
        parameters=[boundary_params], output='screen')
    return (launch.LaunchDescription([
        planner, controller, boundary_planner, launch_testing.actions.ReadyToTest()]),
        {'planner': planner, 'controller': controller, 'boundary_planner': boundary_planner})


class TestExactGlobalEndpoint(unittest.TestCase):
    def test_grid_aligned_global_duration_selects_the_endpoint(self):
        # Single-segment global timing is 4*d/v = 5 s. Target sampling is
        # horizon/20/v = 0.5 s, so the loop exits with t == duration exactly.
        # The previous strict `t > duration` left local_target_pt_ unset here.
        rclpy.init()
        node = rclpy.create_node('target_boundary_test_driver')
        try:
            prefix = '/target_boundary_test/'
            odom_pub = node.create_publisher(Odometry, prefix + 'body_pose', qos_profile_sensor_data)
            arm_pub = node.create_publisher(Bool, prefix + 'execution_enabled', 10)
            splines = []
            subscription = node.create_subscription(Bspline, prefix + 'planning/bspline', splines.append, 10)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.02)
                if odom_pub.get_subscription_count() >= 2 and arm_pub.get_subscription_count() >= 1:
                    break
            else:
                self.fail('Boundary planner subscriptions were not discovered')
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and not splines:
                msg = Odometry()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.header.frame_id = 'gate_test_world'
                msg.pose.pose.position.z = 0.4
                msg.pose.pose.orientation.w = 1.0
                odom_pub.publish(msg)
                arm_pub.publish(Bool(data=True))
                rclpy.spin_once(node, timeout_sec=0.01)
                time.sleep(0.005)
            self.assertTrue(splines, 'Exact target-sampling boundary must produce a trajectory')
            # Uniform cubic endpoint; retiming changes knots but not geometry.
            spline = splines[0]
            points = np.array([[p.x, p.y, p.z] for p in spline.pos_pts])
            endpoint = (points[-3] + 4.0 * points[-2] + points[-1]) / 6.0
            np.testing.assert_allclose(endpoint, [0.25, 0.0, 0.4], atol=0.04)
            node.destroy_subscription(subscription)
        finally:
            node.destroy_node()
            rclpy.shutdown()


class TestGateAndMeasuredRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('gate_route_test_driver')
        prefix = '/gate_route_test/'
        cls.odom_pub = cls.node.create_publisher(Odometry, prefix + 'body_pose', qos_profile_sensor_data)
        cls.arm_pub = cls.node.create_publisher(Bool, prefix + 'execution_enabled', 10)
        cls.splines, cls.commands, cls.markers, cls.all_splines = [], [], [], []
        def on_spline(msg):
            cls.splines.append(msg)
            cls.all_splines.append(msg)
        cls.spline_sub = cls.node.create_subscription(Bspline, prefix + 'planning/bspline', on_spline, 10)
        cls.command_sub = cls.node.create_subscription(Twist, prefix + 'cmd_vel', cls.commands.append, 10)
        cls.marker_sub = cls.node.create_subscription(Marker, prefix + 'goal_point', cls.markers.append, 10)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            rclpy.spin_once(cls.node, timeout_sec=0.02)
            if cls.odom_pub.get_subscription_count() >= 2 and cls.arm_pub.get_subscription_count() >= 2:
                break
        else:
            raise RuntimeError('Both gated node subscriptions must be discovered')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def pump(self, seconds, position=(0.0, 0.0, 0.4), enabled=False):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            msg = Odometry()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = 'gate_test_world'
            msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = position
            msg.pose.pose.orientation.w = 1.0
            self.odom_pub.publish(msg)
            if enabled is not None:
                self.arm_pub.publish(Bool(data=enabled))
            rclpy.spin_once(self.node, timeout_sec=0.01)
            time.sleep(0.005)

    def assert_stopped(self):
        self.assertGreater(len(self.commands), 3)
        recent = [(c.linear.x, c.linear.y, c.angular.z) for c in self.commands[-3:]]
        self.assertTrue(all(values == (0.0, 0.0, 0.0) for values in recent),
                        f'Expected exact stop commands, received {recent}')

    def assert_first_target_only(self, splines):
        self.assertTrue(splines, 'A valid first-target trajectory should be generated')
        self.assertTrue(all(max(p.x for p in s.pos_pts) < 0.48 for s in splines),
                        'Stationary/unarrived robot must never advance to the 0.6 m waypoint')

    def assert_dynamic_limits(self, splines):
        for spline in splines:
            points = np.array([[p.x, p.y, p.z] for p in spline.pos_pts])
            knots = np.asarray(spline.knots)
            degree = spline.order
            self.assertEqual(degree, 3)
            velocities = degree * np.diff(points, axis=0) / np.array([
                knots[i + degree + 1] - knots[i + 1]
                for i in range(len(points) - 1)])[:, None]
            velocity_knots = knots[1:-1]
            accelerations = (degree - 1) * np.diff(velocities, axis=0) / np.array([
                velocity_knots[i + degree] - velocity_knots[i + 1]
                for i in range(len(velocities) - 1)])[:, None]
            self.assertTrue(np.isfinite(velocities).all() and np.isfinite(accelerations).all())
            self.assertLessEqual(np.linalg.norm(velocities, axis=1).max(), 0.2 + 1e-7)
            self.assertLessEqual(np.linalg.norm(accelerations, axis=1).max(), 0.3 + 1e-7)

    def test_disabled_elapsed_time_and_rearm_preserve_route(self):
        # Longer than a nominal short trajectory, but execution has never been enabled.
        self.pump(2.0)
        self.assertEqual(self.splines, [])
        self.assert_stopped()  # zeros remain available for the actuator gate readiness check

        self.pump(1.0, enabled=True)
        self.assert_first_target_only(self.splines)
        first = self.splines[0]
        first_duration = first.knots[len(first.pos_pts)] - first.knots[first.order]
        self.assertLess(first_duration, 20.0)
        # The slower hardware limits lengthen a segment. Wait beyond the actual
        # published duration rather than assuming a fast arbitrary wall time.
        self.pump(first_duration + 0.5, enabled=True)
        self.assertGreaterEqual(len(self.splines), 2)
        self.assert_first_target_only(self.splines)
        self.assertTrue(self.markers)
        self.assertTrue(all(m.header.frame_id == 'gate_test_world' for m in self.markers))

        # XY proximity alone is not stair arrival: Z still differs by 0.3 m.
        self.splines.clear()
        self.pump(first_duration + 0.5, position=(0.25, 0.0, 0.4), enabled=True)
        self.assert_first_target_only(self.splines)

        self.pump(0.2, position=(0.1, 0.0, 0.45), enabled=False)
        self.splines.clear()
        self.pump(1.0, position=(0.1, 0.0, 0.45), enabled=False)
        self.assertEqual(self.splines, [])
        self.assert_stopped()

        self.pump(2.0, position=(0.1, 0.0, 0.45), enabled=True)
        self.assert_first_target_only(self.splines)
        # A rearmed plan uses the measured pose, not a pre-disarm nominal start.
        self.assertTrue(any(abs(s.pos_pts[0].x - 0.1) < 0.05 for s in self.splines))

        # Missing permission heartbeat must stop despite continuing valid odometry.
        self.pump(0.7, position=(0.1, 0.0, 0.45), enabled=None)
        self.splines.clear()
        self.pump(0.4, position=(0.1, 0.0, 0.45), enabled=None)
        self.assertEqual(self.splines, [])
        self.assert_stopped()

        # Only actual 3D arrival permits the second taught waypoint.
        self.pump(0.15, position=(0.1, 0.0, 0.45), enabled=True)
        self.splines.clear()
        self.pump(2.0, position=(0.3, 0.0, 0.7), enabled=True)
        self.assertTrue(any(max(p.x for p in s.pos_pts) > 0.48 for s in self.splines))

        self.splines.clear()
        self.pump(0.7, position=(0.6, 0.0, 1.0), enabled=True)
        self.assertTrue(any(all(abs(p.x - 0.6) < 1e-6 and abs(p.z - 1.0) < 1e-6
                                   for p in s.pos_pts) for s in self.splines),
                        'Final measured arrival must publish an explicit hold trajectory')
        self.assert_stopped()
        self.assert_dynamic_limits(self.all_splines)
