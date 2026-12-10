#!/usr/bin/env python3
"""ROS wiring smoke test, exclusively inside a container with --network none.

This test intentionally uses the real sport API message type, but its only
receiver is the fake robot below. It refuses to run with a non-loopback network
interface. It is excluded from native test_*.py discovery because it needs ROS.
"""

import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import time
import unittest


try:
    interfaces = {name for _index, name in socket.if_nameindex()}
except OSError as exc:
    raise SystemExit(f"Refusing ROS motor-interface smoke test: cannot verify network isolation: {exc}") from exc
if interfaces != {"lo"}:
    raise SystemExit(
        "Refusing ROS motor-interface smoke test outside an isolated loopback-only "
        f"network namespace; use docker run --network none (found {sorted(interfaces)})"
    )

# Do this before importing/initializing ROS. Neither a host DDS configuration nor
# a user's domain/network choice may leak into this synthetic robot test.
os.environ["ROS_DOMAIN_ID"] = "197"
os.environ["ROS_LOCALHOST_ONLY"] = "1"
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ.pop("CYCLONEDDS_URI", None)
os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
os.environ.pop("FASTDDS_DEFAULT_PROFILES_FILE", None)

import rclpy  # noqa: E402
from ament_index_python.packages import get_package_prefix  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402
from unitree_api.msg import Request, Response  # noqa: E402
from louti_bringup.control_gate import ControlGate  # noqa: E402


class FakeRobotAndInputs(Node):
    def __init__(self):
        super().__init__("louti_smoke_fake_robot")
        self.requests = []
        self.armed_messages = []
        self.status_messages = []
        self.inputs_enabled = False
        self.odom_enabled = True
        self.commands_enabled = True
        self.create_subscription(Request, "/api/sport/request", self.requests.append, 10)
        self.create_subscription(Bool, "/louti/armed", lambda m: self.armed_messages.append(m.data), 10)
        self.create_subscription(String, "/louti/gate_status",
                                 lambda m: self.status_messages.append(json.loads(m.data)), 10)
        self.odom_pub = self.create_publisher(Odometry, "/louti/body_odom", qos_profile_sensor_data)
        self.cloud_pub = self.create_publisher(PointCloud2, "/louti/lio/cloud_world", qos_profile_sensor_data)
        self.command_pub = self.create_publisher(Twist, "/louti/cmd_vel", 10)
        self.localization_pub = self.create_publisher(Bool, "/louti/localization_valid", 10)
        self.route_pub = self.create_publisher(Bool, "/louti/route_valid", 10)
        self.arm_client = self.create_client(SetBool, "/louti/arm")
        self.response_pub = self.create_publisher(Response, '/api/sport/response', 10)
        self.create_timer(0.04, self.publish_inputs)

    def publish_inputs(self):
        if not self.inputs_enabled:
            return
        stamp = self.get_clock().now().to_msg()
        if self.odom_enabled:
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "louti_world"
            odom.child_frame_id = "louti_body"
            odom.pose.pose.position.z = 0.4
            odom.pose.pose.orientation.w = 1.0
            self.odom_pub.publish(odom)

        cloud = PointCloud2()
        cloud.header.stamp = stamp
        cloud.header.frame_id = "louti_world"
        cloud.height, cloud.width = 1, 1
        cloud.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                        for i, name in enumerate(("x", "y", "z"))]
        cloud.is_bigendian, cloud.is_dense = False, True
        cloud.point_step, cloud.row_step = 12, 12
        cloud.data = struct.pack("<fff", 1.0, 0.0, 0.0)
        self.cloud_pub.publish(cloud)
        self.localization_pub.publish(Bool(data=True))
        self.route_pub.publish(Bool(data=True))
        if self.commands_enabled:
            command = Twist()
            command.linear.x = 0.10
            self.command_pub.publish(command)


class RosGateSmoke(unittest.TestCase):
    def spin_until(self, predicate, timeout=5.0, message="ROS condition not reached"):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)
            if predicate():
                return
        self.fail(message)

    def spin_for(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=min(0.01, max(0.0, deadline - time.monotonic())))

    def arm(self, enabled):
        future = self.fake.arm_client.call_async(SetBool.Request(data=enabled))
        self.spin_until(future.done, timeout=2.0, message="/louti/arm service did not respond")
        return future.result()

    def test_real_ros_service_messages_watchdog_and_dry_shutdown(self):
        rclpy.init(args=[])
        self.executor = SingleThreadedExecutor()
        self.fake = FakeRobotAndInputs()
        gate = ControlGate()
        self.executor.add_node(self.fake)
        self.executor.add_node(gate)
        try:
            self.spin_until(lambda: self.fake.arm_client.service_is_ready() and gate.check_graph() == "",
                            message="isolated fake sport API graph did not discover the gate")
            self.spin_for(0.25)
            self.assertEqual(self.fake.requests, [], "startup must be silent")
            rejected = self.arm(True)
            self.assertFalse(rejected.success)
            self.assertIn("missing", rejected.message)
            self.assertTrue(self.arm(False).success)
            gate.stop_owned_motion()
            self.spin_for(0.10)
            self.assertEqual(self.fake.requests, [], "dry disarm/shutdown must not issue StopMove")

            self.fake.inputs_enabled = True
            self.spin_until(lambda: gate.gate.blocking_reason(time.monotonic(), gate.check_graph()) == "",
                            message="synthetic ROS inputs failed the gate's real callbacks")
            # Keep sensor heartbeats but suppress new commands across arming.
            self.fake.commands_enabled = False
            accepted = self.arm(True)
            self.assertTrue(accepted.success, accepted.message)
            self.spin_for(0.08)
            self.assertFalse(any(r.header.identity.api_id == 1008 for r in self.fake.requests),
                             "pre-arm command must not be replayed")
            self.fake.commands_enabled = True
            self.spin_until(lambda: any(r.header.identity.api_id == 1008 and json.loads(r.parameter)["x"] > 0
                                       for r in self.fake.requests),
                            message="new command did not exercise the actual Unitree Request contract")
            moves = [r for r in self.fake.requests if r.header.identity.api_id == 1008]
            for request in moves:
                payload = json.loads(request.parameter)
                self.assertEqual(set(payload), {"x", "y", "z"})
                self.assertTrue(all(math.isfinite(value) for value in payload.values()))
                self.assertLessEqual(abs(payload["x"]), 0.20)
                self.assertLessEqual(abs(payload["y"]), 0.08)
                self.assertLessEqual(abs(payload["z"]), 0.35)
                self.assertGreater(request.header.identity.id, 0)
            ids = [r.header.identity.id for r in self.fake.requests]
            self.assertEqual(ids, sorted(set(ids)), "Request identity must increase uniquely")
            matched = moves[-1]
            reply = Response()
            reply.header.identity = matched.header.identity
            reply.header.status.code = 3100  # Synthetic rejection; not a physical error diagnosis.
            self.fake.response_pub.publish(reply)
            self.spin_until(lambda: gate.motion_feedback.status(time.monotonic())['api_response_code'] == 3100,
                            message='Own Sport response was not correlated into diagnostic status')
            self.assertTrue(gate.gate.armed, 'Diagnostic response alone must not grant/revoke ownership')
            self.assertGreater(gate.motion_feedback.sent_count, 0)
            reply.header.identity.id = -1
            reply.header.status.code = 0
            self.fake.response_pub.publish(reply)
            self.spin_for(.05)
            self.assertEqual(gate.motion_feedback.status(time.monotonic())['api_response_code'], 3100)

            # Stall only odometry; command, point cloud and validity callbacks
            # remain active, so this specifically tests the odometry watchdog.
            first_stall_request = len(self.fake.requests)
            self.fake.odom_enabled = False
            self.spin_until(lambda: not gate.gate.armed, timeout=1.0,
                            message="odometry stall did not latch disarm")
            self.assertEqual(gate.gate.reason, "stale odom")
            self.spin_for(0.20)
            stall_requests = self.fake.requests[first_stall_request:]
            self.assertEqual(sum(r.header.identity.api_id == 1003 for r in stall_requests), 3)
            last_stop = max(i for i, r in enumerate(self.fake.requests) if r.header.identity.api_id == 1003)
            self.assertFalse(any(r.header.identity.api_id == 1008 for r in self.fake.requests[last_stop + 1:]))
            self.assertFalse(self.fake.armed_messages[-1])

            # Sensor recovery must not silently restart the robot.
            request_count = len(self.fake.requests)
            self.fake.odom_enabled = True
            self.spin_for(0.35)
            self.assertFalse(gate.gate.armed)
            self.assertEqual(len(self.fake.requests), request_count)

            # A later explicit arm is allowed; owned shutdown emits bounded
            # StopMove messages through the actual ROS serialization path.
            rearm = self.arm(True)
            self.assertTrue(rearm.success, rearm.message)
            self.spin_until(lambda: len(self.fake.requests) > request_count and
                            self.fake.requests[-1].header.identity.api_id == 1008)
            # Drain callbacks before taking the shutdown baseline.
            self.spin_for(0.05)
            gate.stop_owned_motion()
            self.spin_for(0.20)
            tail = self.fake.requests[-3:]
            self.assertEqual([r.header.identity.api_id for r in tail], [1003, 1003, 1003])
            count_after_stop = len(self.fake.requests)
            self.spin_for(0.20)
            self.assertEqual(len(self.fake.requests), count_after_stop)
        finally:
            gate.stop_owned_motion()
            self.executor.remove_node(gate)
            self.executor.remove_node(self.fake)
            gate.destroy_node()
            self.fake.destroy_node()
            self.executor.shutdown()
            rclpy.shutdown()

    def test_installed_entrypoint_starts_and_accepts_sigterm_while_disarmed(self):
        executable = (Path(get_package_prefix("louti_bringup")) / "lib/louti_bringup/control_gate")
        self.assertTrue(executable.is_file(), f"Missing installed console entrypoint: {executable}")
        self.assertTrue(os.access(executable, os.X_OK))
        with tempfile.TemporaryDirectory(prefix="louti-gate-smoke-") as directory:
            log_path = Path(directory) / "gate.log"
            with log_path.open("w+") as logfile:
                process = subprocess.Popen([str(executable)], stdin=subprocess.DEVNULL,
                                           stdout=logfile, stderr=subprocess.STDOUT,
                                           env=os.environ.copy())
                try:
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline:
                        text = log_path.read_text()
                        if "Go2 motor gate is DISARMED" in text:
                            break
                        if process.poll() is not None:
                            self.fail(f"Installed gate exited during startup:\n{text}")
                        time.sleep(0.05)
                    else:
                        self.fail(f"Installed gate did not finish startup:\n{log_path.read_text()}")
                    process.send_signal(signal.SIGTERM)
                    self.assertEqual(process.wait(timeout=5.0), 0, log_path.read_text())
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
