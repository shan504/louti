"""Explicitly armed, watchdog-protected Go2 sport API gateway.

No robot API request is published before a successful /louti/arm request.
This bridge does not select a gait, stand the robot up, or assess stair support.
"""

import json
import math
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool
from unitree_api.msg import Request

from .safety import Limits, SafetyGate, fresh_header


class ControlGate(Node):
    def __init__(self):
        super().__init__("louti_control_gate")
        parameter_defaults = {
            "odom_timeout_sec": 0.30, "cloud_timeout_sec": 0.50,
            "cmd_timeout_sec": 0.25, "validity_timeout_sec": 0.50,
            "future_stamp_tolerance_sec": 0.10,
            "max_vx": 0.20, "max_vy": 0.08, "max_yaw": 0.35,
            "max_linear_accel": 0.30, "max_yaw_accel": 0.60,
            "expected_odom_frame": "louti_world", "expected_cloud_frame": "louti_world",
        }
        self.parameters = {name: self.declare_parameter(name, value).value
                           for name, value in parameter_defaults.items()}
        self.gate = SafetyGate(Limits(
            odom_timeout=self.parameters["odom_timeout_sec"],
            cloud_timeout=self.parameters["cloud_timeout_sec"],
            command_timeout=self.parameters["cmd_timeout_sec"],
            validity_timeout=self.parameters["validity_timeout_sec"],
            max_vx=self.parameters["max_vx"], max_vy=self.parameters["max_vy"],
            max_yaw=self.parameters["max_yaw"],
            max_linear_accel=self.parameters["max_linear_accel"],
            max_yaw_accel=self.parameters["max_yaw_accel"],
        ))
        future = self.parameters["future_stamp_tolerance_sec"]
        if isinstance(future, bool) or not math.isfinite(future) or future < 0:
            raise ValueError("future_stamp_tolerance_sec must be finite and nonnegative")
        if bool(self.get_parameter("use_sim_time").value):
            raise ValueError("The physical control gate cannot use simulated time")
        for name in ("expected_odom_frame", "expected_cloud_frame"):
            if not self.parameters[name]:
                raise ValueError(f"{name} must be explicit")

        self.api_pub = self.create_publisher(Request, "/api/sport/request", 10)
        self.armed_pub = self.create_publisher(Bool, "/louti/armed", 10)
        self.status_pub = self.create_publisher(String, "/louti/gate_status", 10)
        self.create_subscription(Twist, "/louti/cmd_vel", self.on_command, 10)
        self.create_subscription(Odometry, "/louti/body_odom", self.on_odom,
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/louti/lio/cloud_world", self.on_cloud,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, "/louti/localization_valid",
                                 lambda m: self.gate.update_sensor("localization", time.monotonic(), m.data), 10)
        self.create_subscription(Bool, "/louti/route_valid",
                                 lambda m: self.gate.update_sensor("route", time.monotonic(), m.data), 10)
        self.create_service(SetBool, "/louti/arm", self.on_arm)
        self.last_source_stamp = {}
        self.source_monotonic_stamp = {}
        self.last_graph_check = -math.inf
        self.last_status = -math.inf
        self.graph_conflict = "graph discovery pending"
        self.request_id = 0
        self.create_timer(0.02, self.on_timer)
        self.get_logger().info("Go2 motor gate is DISARMED; no sport API commands are being sent")

    def valid_header(self, name, header, timeout):
        stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        ros_now = self.get_clock().now().nanoseconds * 1e-9
        expected = self.parameters[f"expected_{name}_frame"]
        previous = self.last_source_stamp.get(name, -math.inf)
        valid = (header.frame_id == expected and stamp > previous and
                 fresh_header(stamp, ros_now, timeout,
                              self.parameters["future_stamp_tolerance_sec"]))
        if valid:
            self.last_source_stamp[name] = stamp
            # A message already aged at receipt must expire after the remaining
            # allowance, not receive a second full watchdog period.
            self.source_monotonic_stamp[name] = time.monotonic() - max(0.0, ros_now - stamp)
        return valid

    def on_odom(self, msg):
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                  t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z)
        valid = (all(math.isfinite(v) for v in values)
                 and abs(sum(v*v for v in (q.x, q.y, q.z, q.w)) - 1.0) < 0.02
                 and self.valid_header("odom", msg.header, self.gate.limits.odom_timeout))
        self.gate.update_sensor("odom", self.source_monotonic_stamp.get("odom", time.monotonic()), valid)

    def on_cloud(self, msg):
        fields = {f.name: f for f in msg.fields}
        valid = (msg.width * msg.height > 0 and msg.point_step > 0
                 and len(msg.data) >= msg.row_step * msg.height
                 and msg.row_step >= msg.point_step * msg.width
                 and all(name in fields and fields[name].datatype in (7, 8)
                         and fields[name].count == 1
                         and 0 <= fields[name].offset
                         and fields[name].offset + (4 if fields[name].datatype == 7 else 8) <= msg.point_step
                         for name in ("x", "y", "z"))
                 and self.valid_header("cloud", msg.header, self.gate.limits.cloud_timeout))
        self.gate.update_sensor("cloud", self.source_monotonic_stamp.get("cloud", time.monotonic()), valid)

    def on_command(self, msg):
        values = (msg.linear.x, msg.linear.y, msg.linear.z,
                  msg.angular.x, msg.angular.y, msg.angular.z)
        valid = (all(math.isfinite(v) for v in values)
                 and abs(msg.linear.z) < 1e-9
                 and abs(msg.angular.x) < 1e-9 and abs(msg.angular.y) < 1e-9)
        self.gate.update_command(time.monotonic(), msg.linear.x, msg.linear.y,
                                 msg.angular.z, valid)

    def check_graph(self):
        """Naming is not ownership: refuse concurrent writers and duplicate gates."""
        try:
            if self.count_publishers("/cmd_vel"):
                return "other /cmd_vel publisher exists; stop the farm/control stack first"
            for topic in ("/louti/cmd_vel", "/louti/route_valid"):
                if self.count_publishers(topic) != 1:
                    return topic + " must have exactly one indoor navigation publisher"
            own = (self.get_name(), self.get_namespace())
            nodes = self.get_node_names_and_namespaces()
            if sum(tuple(item) == own for item in nodes) != 1:
                return "duplicate gate node or graph discovery incomplete"
            writers = self.get_publishers_info_by_topic("/api/sport/request")
            if len(writers) != 1:
                return "sport API must have exactly this gate as its only publisher"
            writer = writers[0]
            if (writer.node_name, writer.node_namespace) != own:
                return "another sport API publisher owns the output"
            if self.count_subscribers("/api/sport/request") < 1:
                return "no robot sport API subscriber discovered"
            return ""
        except Exception as exc:
            self.get_logger().error(f"Graph check failed: {exc}")
            return "cannot verify exclusive command ownership"

    def on_arm(self, request, response):
        if request.data:
            self.graph_conflict = self.check_graph()
            self.last_graph_check = time.monotonic()
            response.success, response.message = self.gate.arm(self.last_graph_check, self.graph_conflict)
        else:
            self.gate.disarm("operator disarmed")
            response.success, response.message = True, "disarmed; StopMove requested if this gate was armed"
        self.publish_status(time.monotonic())
        return response

    def publish_actuation(self, action):
        if action is None:
            return
        req = Request()
        self.request_id = max(self.request_id + 1, time.time_ns())
        req.header.identity.id = self.request_id
        if action.kind == "stop":
            req.header.identity.api_id = 1003
            req.parameter = "{}"
        elif action.kind == "move":
            req.header.identity.api_id = 1008
            req.parameter = json.dumps({"x": action.vx, "y": action.vy, "z": action.yaw},
                                       allow_nan=False, separators=(",", ":"))
        else:
            raise ValueError("Unknown actuation")
        self.api_pub.publish(req)

    def publish_status(self, now):
        self.last_status = now
        block = self.gate.blocking_reason(now, self.graph_conflict)
        self.armed_pub.publish(Bool(data=self.gate.armed))
        self.status_pub.publish(String(data=json.dumps({
            "armed": self.gate.armed, "reason": self.gate.reason,
            "ready_to_arm": not self.gate.armed and not block and not self.gate.pending_stops,
            "blocking": block, "pending_stops": self.gate.pending_stops,
        }, ensure_ascii=False)))

    def on_timer(self):
        now = time.monotonic()
        # Verify ownership every 100 ms, and synchronously on every arm request.
        if now - self.last_graph_check >= 0.10:
            self.graph_conflict = self.check_graph()
            self.last_graph_check = now
        self.publish_actuation(self.gate.step(now, self.graph_conflict))
        if now - self.last_status >= 0.20:
            self.publish_status(now)

    def stop_owned_motion(self):
        self.gate.disarm("gate shutting down")
        # Bounded stop sequence; dry-run shutdown never sends motor commands.
        for _ in range(3):
            action = self.gate.step(time.monotonic())
            if action is None:
                break
            self.publish_actuation(action)
            time.sleep(0.02)


def main(args=None):
    # Keep the ROS context alive long enough to publish a final StopMove when
    # Ctrl-C or docker stop sends a signal. The SDK's independent command
    # timeout remains necessary for SIGKILL, network loss and host failure.
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    previous_handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    node = None
    try:
        node = ControlGate()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node is not None:
                try:
                    if rclpy.ok():
                        node.stop_owned_motion()
                finally:
                    node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
            for sig, previous in previous_handlers.items():
                signal.signal(sig, previous)
