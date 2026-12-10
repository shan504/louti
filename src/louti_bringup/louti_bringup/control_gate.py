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
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool
from unitree_api.msg import Request, Response

from .safety import Limits, SafetyGate, fresh_header, GATE_STATUS_PERIOD
from .sport_ownership import SportOwnership, request_fingerprint
from .motion_feedback import MotionFeedback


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
        self.motion_feedback = MotionFeedback()
        self.measured_speed = self.measured_speed_at = None
        self.create_subscription(Response, '/api/sport/response', self.on_sport_response,
                                 qos_profile_sensor_data)
        self.sport_ownership = SportOwnership(time.monotonic())
        # Best-effort requested QoS also matches native reliable publishers.
        # A bounded, deeper queue observes all API traffic without decoding any
        # point clouds or issuing probe requests to the physical robot.
        self.api_observer = self.create_subscription(
            Request, "/api/sport/request", self.on_sport_request,
            QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT))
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
        self.reported_stop_sequence = 0
        self.last_stop_status = None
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
        if valid:
            self.measured_speed = math.hypot(t.linear.x, t.linear.y)
            self.measured_speed_at = time.monotonic()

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
        """Reject ROS competitors; monitor actual native DDS control requests."""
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
            reason = self.sport_ownership.update_graph(writers, own, time.monotonic())
            if reason:
                return reason
            # This gate now subscribes for observation; it is not the robot.
            subscribers = self.get_subscriptions_info_by_topic("/api/sport/request")
            if not any((s.node_name, s.node_namespace) != own for s in subscribers):
                return "no robot sport API subscriber discovered"
            return ""
        except Exception as exc:
            self.get_logger().error(f"Graph check failed: {exc}")
            return "cannot verify exclusive command ownership"

    def on_sport_request(self, msg, info=None):
        now = time.monotonic()
        # Humble's executor invokes callback(msg); its metadata contains only
        # source/receipt timestamps, not publisher_gid. Correlate every field
        # of an actually published request once, with a bounded expiry.
        try:
            fingerprint = request_fingerprint(msg)
        except (TypeError, ValueError, AttributeError):
            fingerprint = None
        gid = info.get('publisher_gid') if isinstance(info, dict) else getattr(info, 'publisher_gid', None)
        reason = self.sport_ownership.observe(
            gid, msg.header.identity.api_id, now, fingerprint)
        if reason:
            self.graph_conflict = reason
            self.gate.disarm(reason)
            # An external stop/move/mode request revokes ownership immediately,
            # without waiting for the next graph poll. Dry startup stays silent.
            self.publish_actuation(self.gate.step(now, reason))
            self.publish_status(now)
            self.get_logger().warn(reason, throttle_duration_sec=2.0)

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

    def on_sport_response(self, msg):
        identity = msg.header.identity
        code = msg.header.status.code
        if self.motion_feedback.response(identity.id, identity.api_id, code, time.monotonic()) and code != 0:
            self.get_logger().warning(f'Go2 Sport 返回非零状态：api={identity.api_id}, code={code}',
                                      throttle_duration_sec=2.)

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
        self.sport_ownership.remember_own(request_fingerprint(req), time.monotonic())
        self.api_pub.publish(req)
        self.motion_feedback.sent(self.request_id, req.header.identity.api_id,
                                  (action.vx, action.vy, action.yaw), time.monotonic())

    def publish_status(self, now):
        # on_timer's timestamp precedes publish_actuation. Sample after that
        # publication so a fresh request cannot acquire a negative age.
        now = time.monotonic()
        self.last_status = now
        if self.gate.last_stop is None:
            self.last_stop_status = None
        elif self.gate.stop_sequence != self.reported_stop_sequence:
            event = self.gate.last_stop
            def age(stamp):
                return now-stamp if math.isfinite(stamp) else None
            self.last_stop_status = dict(sequence=event['sequence'], reason=event['reason'],
                command_input=[v if math.isfinite(v) else None for v in event['command'][2]]
                              if event['command'] else None,
                command_age_sec=age(event['command'][0]) if event['command'] else None,
                sensor_age_sec={k: age(v[0]) for k, v in event['samples'].items()},
                sensor_valid={k: v[1] for k, v in event['samples'].items()})
            self.reported_stop_sequence = self.gate.stop_sequence
            self.get_logger().warning('GATE_STOP '+json.dumps(self.last_stop_status, ensure_ascii=False))
        block = self.gate.blocking_reason(now, self.graph_conflict)
        self.armed_pub.publish(Bool(data=self.gate.armed))
        self.status_pub.publish(String(data=json.dumps({
            "armed": self.gate.armed, "reason": self.gate.reason,
            "ready_to_arm": not self.gate.armed and not block and not self.gate.pending_stops,
            "blocking": block, "pending_stops": self.gate.pending_stops,
            "last_stop": self.last_stop_status,
            "status_period_sec": GATE_STATUS_PERIOD,
            "sport_ownership": self.sport_ownership.status(),
            "command_input": list(self.gate.command[2]) if self.gate.command else None,
            "command_input_age_sec": now-self.gate.command[0] if self.gate.command else None,
            "measured_speed_mps": self.measured_speed,
            "measured_speed_age_sec": now-self.measured_speed_at if self.measured_speed_at is not None else None,
            "max_vx": self.parameters["max_vx"],
            **self.motion_feedback.status(now),
        }, ensure_ascii=False)))

    def on_timer(self):
        now = time.monotonic()
        # Verify ownership every 100 ms, and synchronously on every arm request.
        if now - self.last_graph_check >= 0.10:
            self.graph_conflict = self.check_graph()
            self.last_graph_check = now
        self.publish_actuation(self.gate.step(now, self.graph_conflict))
        if (now - self.last_status >= GATE_STATUS_PERIOD
                or self.gate.stop_sequence != self.reported_stop_sequence):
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
