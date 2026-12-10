"""Validate Livox point/IMU ROS timestamps without rebasing either stream.

The pinned Livox driver already emits host timestamps when unsynchronized, or
absolute PTP/GPS timestamps when synchronized. A point cloud is stamped at its
first point, before scan accumulation and transport. Using its receipt time as
an epoch anchor would therefore add that latency to later IMU stamps. Preserve
the supplied ROS stamps and timebase with zero offset. A different sensor epoch
is unsupported: fix the source clock instead of shifting a live mapping session.
Any clock discontinuity or stale active stream latches a fault; restart the
mapping session after fixing its cause. IMU values and point offsets are intact.

Core classes deliberately have no ROS dependency so timing failures can be tested
without starting hardware or publishing movement.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
import math
import time
from typing import Any


NS = 1_000_000_000


@dataclass(frozen=True)
class Sample:
    stream: str
    source_ns: int
    ros_ns: int
    mono_ns: int
    timebase_ns: int | None = None
    payload: Any = None


@dataclass(frozen=True)
class AlignedSample:
    sample: Sample
    stamp_ns: int
    timebase_ns: int | None


class SensorClock:
    """One ROS epoch, two streams, no timestamp rebasing or fault recovery."""

    def __init__(self, *, max_age_sec: float = 0.5, max_future_sec: float = 0.15,
                 stream_timeout_sec: float = 0.5, clock_jump_sec: float = 0.25,
                 preinit_queue_size: int = 256, timebase_tolerance_ns: int = 1000):
        durations = (max_age_sec, max_future_sec, stream_timeout_sec, clock_jump_sec)
        if any(not math.isfinite(x) or x <= 0 for x in durations):
            raise ValueError("Clock timing limits must be positive and finite")
        if isinstance(preinit_queue_size, bool) or preinit_queue_size < 1:
            raise ValueError("preinit_queue_size must be positive")
        if timebase_tolerance_ns < 0:
            raise ValueError("timebase_tolerance_ns must not be negative")
        self.max_age_ns = round(max_age_sec * NS)
        self.max_future_ns = round(max_future_sec * NS)
        self.timeout_ns = round(stream_timeout_sec * NS)
        self.clock_jump_ns = round(clock_jump_sec * NS)
        self.queue_size = int(preinit_queue_size)
        self.timebase_tolerance_ns = int(timebase_tolerance_ns)
        # None waits for the first LiDAR; the only supported active offset is 0.
        self.offset_ns: int | None = None
        self.fault = ""
        self._pending: deque[Sample] = deque()
        self._last_source: dict[str, int] = {}
        self._last_receipt: dict[str, int] = {}
        self._last_aligned: dict[str, int] = {}
        self._last_clock: tuple[int, int] | None = None
        self._ever_healthy = False

    def _fail(self, message: str) -> bool:
        if not self.fault:
            self.fault = message
        self._pending.clear()
        return False

    def _check_clock(self, ros_ns: int, mono_ns: int) -> bool:
        if self.fault:
            return False
        if ros_ns <= 0 or mono_ns < 0:
            return self._fail("Invalid ROS/monotonic receipt clock")
        if self._last_clock is not None:
            old_ros, old_mono = self._last_clock
            elapsed = mono_ns - old_mono
            if elapsed < 0:
                return self._fail("Monotonic receipt clock moved backwards")
            if abs((ros_ns - old_ros) - elapsed) > self.clock_jump_ns:
                return self._fail("ROS clock jumped relative to monotonic time")
        self._last_clock = (ros_ns, mono_ns)
        return True

    def _check_age(self, stream: str, stamp_ns: int, now_ros_ns: int) -> bool:
        age = now_ros_ns - stamp_ns
        if age > self.max_age_ns:
            return self._fail(f"{stream} stamp is stale in ROS time; source stamps must "
                              "share the ROS epoch (automatic epoch rebasing is unsupported)")
        if age < -self.max_future_ns:
            return self._fail(f"{stream} stamp is in the future in ROS time; source stamps "
                              "must share the ROS epoch (automatic epoch rebasing is unsupported)")
        return True

    def _align(self, sample: Sample, now_ros_ns: int) -> AlignedSample | None:
        assert self.offset_ns is not None
        aligned = sample.source_ns + self.offset_ns
        if aligned <= 0 or aligned // NS > 2_147_483_647:
            self._fail("Aligned stamp is outside ROS Time range")
            return None
        if not self._check_age(sample.stream, aligned, now_ros_ns):
            return None
        timebase = (None if sample.timebase_ns is None else
                    sample.timebase_ns + self.offset_ns)
        if timebase is not None and not 0 < timebase < 2**64:
            self._fail("Aligned LiDAR timebase is outside uint64 range")
            return None
        return AlignedSample(sample, aligned, timebase)

    def accept(self, sample: Sample) -> list[AlignedSample]:
        """Accept one packet; first LiDAR can also release buffered IMU packets."""
        if not self._check_clock(sample.ros_ns, sample.mono_ns):
            return []
        if sample.stream not in ("lidar", "imu"):
            self._fail("Unknown sensor stream")
            return []
        if sample.source_ns <= 0:
            self._fail(f"{sample.stream} has a zero or negative source stamp")
            return []
        previous = self._last_source.get(sample.stream)
        if previous is not None and sample.source_ns <= previous:
            self._fail(f"{sample.stream} stamp reset, repeated, or moved backwards")
            return []
        if sample.stream == "lidar":
            if (sample.timebase_ns is None or sample.timebase_ns <= 0 or
                    abs(sample.timebase_ns - sample.source_ns) > self.timebase_tolerance_ns):
                self._fail("LiDAR timebase does not match first-point header stamp")
                return []
        elif sample.timebase_ns is not None:
            self._fail("IMU packet unexpectedly has a LiDAR timebase")
            return []
        # A paused publisher must not resume the same live map automatically.
        if self._ever_healthy and any(
                sample.mono_ns - previous_receipt > self.timeout_ns
                for previous_receipt in self._last_receipt.values()):
            self._fail("Sensor stream timed out; restart the mapping session")
            return []
        self._last_source[sample.stream] = sample.source_ns
        self._last_receipt[sample.stream] = sample.mono_ns

        if self.offset_ns is None and sample.stream == "imu":
            # Reject a bad source clock when received; later prefix trimming
            # must never hide an already stale or future IMU packet.
            if not self._check_age(sample.stream, sample.source_ns, sample.ros_ns):
                return []
            self._pending.append(sample)
            # Before the first LiDAR, nothing is valid/published. Keep only a
            # short recent IMU prefix; old pre-start data never enters the LIO.
            while self._pending and (
                    len(self._pending) > self.queue_size or
                    sample.mono_ns - self._pending[0].mono_ns > self.max_age_ns):
                self._pending.popleft()
            return []

        candidates = [sample]
        if self.offset_ns is None:
            # Driver stamps already use ROS time. Never add the first scan's
            # accumulation/queue latency to either stream's source timestamps.
            self.offset_ns = 0
            if self._pending and not self._check_age(
                    "imu", self._pending[-1].source_ns, sample.ros_ns):
                return []
            # Fresh-on-receipt IMU packets can age out while this node waits
            # for its first LiDAR. Drop only that unpublished prefix; the
            # newest buffered IMU and current LiDAR must still pass all checks.
            candidates = [pending for pending in self._pending
                          if sample.ros_ns - pending.source_ns <= self.max_age_ns] + candidates
            self._pending.clear()
            candidates.sort(key=lambda item: item.source_ns)

        accepted = []
        for candidate in candidates:
            aligned = self._align(candidate, sample.ros_ns)
            if aligned is None:
                return []  # Reject this entire release batch atomically.
            accepted.append(aligned)
        for aligned in accepted:
            self._last_aligned[aligned.sample.stream] = aligned.stamp_ns
        self._ever_healthy = self._ever_healthy or self._fresh(sample.ros_ns, sample.mono_ns)
        return accepted

    def _fresh(self, ros_ns: int, mono_ns: int) -> bool:
        if self.offset_ns is None or self.fault:
            return False
        if set(self._last_aligned) != {"lidar", "imu"}:
            return False
        return all(0 <= mono_ns - self._last_receipt[name] <= self.timeout_ns and
                   -self.max_future_ns <= ros_ns - self._last_aligned[name] <= self.max_age_ns
                   for name in ("lidar", "imu"))

    def healthy(self, ros_ns: int, mono_ns: int) -> bool:
        if not self._check_clock(ros_ns, mono_ns):
            return False
        fresh = self._fresh(ros_ns, mono_ns)
        if self._ever_healthy and not fresh:
            return self._fail("Sensor stream became stale; restart the mapping session")
        self._ever_healthy = self._ever_healthy or fresh
        return fresh


def aligned_message(aligned: AlignedSample):
    """Copy stamp-bearing fields, sharing untouched sensor arrays read-only.

    A CustomMsg contains thousands of points. Deep-copying that array on every
    scan adds avoidable latency; rclpy.publish serializes the message before
    returning, and neither this node nor its callbacks mutate the shared points
    or IMU vectors. The input header and stamp remain unchanged.
    """
    original = aligned.sample.payload
    result = copy(original)
    result.header = copy(original.header)
    result.header.stamp = copy(original.header.stamp)
    result.header.stamp.sec, result.header.stamp.nanosec = divmod(aligned.stamp_ns, NS)
    if aligned.timebase_ns is not None:
        result.timebase = aligned.timebase_ns
    return result


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from livox_ros_driver2.msg import CustomMsg
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Bool

    class SensorClockNode(Node):
        def __init__(self):
            super().__init__("louti_sensor_clock")
            defaults = {"max_age_sec": 0.5, "max_future_sec": 0.15,
                        "stream_timeout_sec": 0.5, "clock_jump_sec": 0.25,
                        "preinit_queue_size": 256, "timebase_tolerance_ns": 1000}
            params = {name: self.declare_parameter(name, value).value
                      for name, value in defaults.items()}
            self.clock_alignment = SensorClock(**params)
            heartbeat_hz = float(self.declare_parameter("heartbeat_hz", 10.0).value)
            if not math.isfinite(heartbeat_hz) or heartbeat_hz <= 0:
                raise ValueError("heartbeat_hz must be positive and finite")
            output_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.VOLATILE)
            self.outputs = {
                "lidar": self.create_publisher(CustomMsg, "/louti/livox/lidar", output_qos),
                "imu": self.create_publisher(Imu, "/louti/livox/imu", output_qos)}
            self.status = self.create_publisher(Bool, "/louti/sensor_clock_valid", 10)
            self.create_subscription(CustomMsg, "/louti/raw/lidar",
                                     lambda msg: self.receive("lidar", msg), qos_profile_sensor_data)
            self.create_subscription(Imu, "/louti/raw/imu",
                                     lambda msg: self.receive("imu", msg), qos_profile_sensor_data)
            self.create_timer(1.0 / heartbeat_hz, self.heartbeat)
            self.reported_fault = ""
            self.status.publish(Bool(data=False))

        def receive(self, stream, msg):
            now_ros = self.get_clock().now().nanoseconds
            now_mono = time.monotonic_ns()
            stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
            sample = Sample(stream, stamp, now_ros, now_mono,
                            msg.timebase if stream == "lidar" else None, msg)
            for aligned in self.clock_alignment.accept(sample):
                self.outputs[aligned.sample.stream].publish(aligned_message(aligned))
            if self.clock_alignment.fault:
                self.report_fault()

        def report_fault(self):
            self.status.publish(Bool(data=False))
            if self.reported_fault != self.clock_alignment.fault:
                self.reported_fault = self.clock_alignment.fault
                self.get_logger().error(self.reported_fault)

        def heartbeat(self):
            valid = self.clock_alignment.healthy(self.get_clock().now().nanoseconds,
                                                  time.monotonic_ns())
            self.status.publish(Bool(data=valid))
            if self.clock_alignment.fault:
                self.report_fault()

    rclpy.init(args=args)
    node = None
    try:
        node = SensorClockNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            if rclpy.ok():
                node.status.publish(Bool(data=False))
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
