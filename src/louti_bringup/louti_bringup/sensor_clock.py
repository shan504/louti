"""Validate Livox point/IMU ROS timestamps without rebasing either stream.

The pinned Livox driver already emits host timestamps when unsynchronized, or
absolute PTP/GPS timestamps when synchronized. A point cloud is stamped at its
first point, before scan accumulation and transport. Using its receipt time as
an epoch anchor would therefore add that latency to later IMU stamps. Preserve
the supplied ROS stamps and timebase with zero offset. A different sensor epoch
is unsupported: fix the source clock instead of shifting a live mapping session.
Startup drains old packets without output until both streams remain fresh for a
bounded settling interval. Once output starts, validate source age when each
packet arrives and check stream silence using monotonic receipt times. Do not
re-age a previously accepted scan between arrivals: its first-point stamp already
includes accumulation/transport delay. Clock discontinuities, invalid incoming
packets and actual stream timeouts still latch a fault. IMU values and point
offsets are intact. Downstream odometry/command freshness remains independent.

Core classes deliberately have no ROS dependency so timing failures can be tested
without starting hardware or publishing movement.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
import math
import struct
import time
from typing import Any


NS = 1_000_000_000
MAX_FRAME_ID_BYTES = 1024


def serialized_sensor_stamp(payload: bytes, stream: str) -> tuple[int, int | None]:
    """Read the bounded CDR1 header only; never deserialize a point array.

    CDR alignment starts AFTER the four-byte encapsulation, not at byte zero.
    Both CDR1 endiannesses are supported. Encapsulation options, including DDS
    tail padding, are preserved rather than rewritten. Typed ROS serialization
    tests verify this layout against the installed Humble message generators.
    """
    if not isinstance(payload, bytes):
        raise ValueError("Serialized sensor input must be bytes")
    if stream not in ("lidar", "imu"):
        raise ValueError("Unknown serialized sensor stream")
    if len(payload) < 16:
        raise ValueError("Truncated CDR encapsulation or Header")
    kind = payload[:2]
    if kind not in (b"\x00\x00", b"\x00\x01"):
        raise ValueError("Unsupported CDR representation; require CDR1 BE or LE")
    endian = "<" if kind == b"\x00\x01" else ">"
    sec, nanosec, frame_size = struct.unpack_from(endian + "iII", payload, 4)
    if sec < 0 or nanosec >= NS:
        raise ValueError("Malformed ROS header stamp")
    if not 1 <= frame_size <= MAX_FRAME_ID_BYTES:
        raise ValueError("Invalid or oversized CDR frame_id length")
    frame_end = 16 + frame_size
    if frame_end > len(payload):
        raise ValueError("Truncated CDR frame_id")
    frame = payload[16:frame_end]
    if frame[-1] != 0 or b"\x00" in frame[:-1]:
        raise ValueError("Malformed NUL-terminated CDR frame_id")
    try:
        frame[:-1].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Malformed UTF-8 CDR frame_id") from exc
    aligned = 4 + ((12 + frame_size + 7) // 8) * 8
    stamp = sec * NS + nanosec
    if stream == "imu":
        if len(payload) < aligned + 37 * 8:
            raise ValueError("Truncated serialized IMU")
        return stamp, None
    if len(payload) < aligned + 20:
        raise ValueError("Truncated CustomMsg timebase or point metadata")
    timebase, point_num = struct.unpack_from(endian + "QI", payload, aligned)
    count = struct.unpack_from(endian + "I", payload, aligned + 16)[0]
    if point_num != count:
        raise ValueError("CustomMsg point_num does not match serialized sequence")
    # Each CustomPoint has 19 data bytes; the next point starts on a 4-byte
    # boundary. Check the byte extent arithmetically without touching points.
    required = aligned + 20 + (20 * count - 1 if count else 0)
    if len(payload) < required:
        raise ValueError("Truncated serialized CustomPoint sequence")
    return stamp, timebase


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
            return self._fail(f"{stream} stamp is stale in ROS time; "
                              f"arrival_age={age / NS:.3f}s, limit={self.max_age_ns / NS:.3f}s; source stamps must "
                              "share the ROS epoch (automatic epoch rebasing is unsupported)")
        if age < -self.max_future_ns:
            return self._fail(f"{stream} stamp is in the future in ROS time; "
                              f"arrival_age={age / NS:.3f}s, future_limit={self.max_future_ns / NS:.3f}s; source stamps "
                              "must share the ROS epoch (automatic epoch rebasing is unsupported)")
        return True

    def _receipt_timeout(self, ros_ns: int, mono_ns: int) -> str:
        """Name the missing stream, separately from source age on arrival."""
        expired = []
        for stream, received in self._last_receipt.items():
            gap = mono_ns - received
            if gap > self.timeout_ns:
                source = self._last_source[stream]
                expired.append(
                    f"{stream}: receipt_gap={gap / NS:.3f}s "
                    f"> {self.timeout_ns / NS:.3f}s, "
                    f"last_source_age={(ros_ns - source) / NS:.3f}s")
        return ("Sensor stream timed out (stale receipt); " + "; ".join(expired) +
                "; restart the mapping session" if expired else "")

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
        timeout = self._receipt_timeout(sample.ros_ns, sample.mono_ns)
        if self._ever_healthy and timeout:
            self._fail(timeout)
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
        # Source stamps passed _check_age at receipt (and buffered IMUs passed
        # again at release). A 450 ms-old scan arriving every 100 ms is valid;
        # rechecking its stamp at +90 ms used to latch the entire sensor relay
        # permanently even while 200 Hz IMU and 10 Hz LiDAR kept arriving.
        # Only a real receive gap is a stream timeout. This is relay health,
        # not permission to move on an old LIO pose; that has its own watchdog.
        return all(0 <= mono_ns - self._last_receipt[name] <= self.timeout_ns
                   for name in ("lidar", "imu"))

    def healthy(self, ros_ns: int, mono_ns: int) -> bool:
        if not self._check_clock(ros_ns, mono_ns):
            return False
        timeout = self._receipt_timeout(ros_ns, mono_ns)
        if self._ever_healthy and timeout:
            return self._fail(timeout)
        fresh = self._fresh(ros_ns, mono_ns)
        self._ever_healthy = self._ever_healthy or fresh
        return fresh


class StartupSensorClock:
    """Drain startup backlog, then hand over once to the strict live clock.

    This is a publication gate, not clock calibration. Source timestamps are
    never moved. The strict SensorClock remains responsible for every packet
    after the first publication, with no automatic recovery.
    """

    def __init__(self, *, startup_warmup_sec: float = 1.0,
                 startup_timeout_sec: float = 10.0,
                 startup_min_lidar: int = 3, startup_min_imu: int = 5,
                 **clock_options):
        if (not math.isfinite(startup_warmup_sec) or startup_warmup_sec <= 0 or
                not math.isfinite(startup_timeout_sec) or
                startup_timeout_sec <= startup_warmup_sec):
            raise ValueError("Startup timeout must exceed a positive finite warmup")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (startup_min_lidar, startup_min_imu)):
            raise ValueError("Startup sample counts must be positive integers")
        self._options = clock_options
        self._guard = SensorClock(**clock_options)
        self._active: SensorClock | None = None
        self.warmup_ns = round(startup_warmup_sec * NS)
        self.deadline_ns = round(startup_timeout_sec * NS)
        self.minimum = {"lidar": startup_min_lidar, "imu": startup_min_imu}
        self._started_ns: int | None = None
        self._warmup_started_ns: int | None = None
        self._last_source: dict[str, int] = {}
        self._last_good: dict[str, Sample] = {}
        self._imus: deque[Sample] = deque()
        self._counts = {"lidar": 0, "imu": 0}
        self.received = {"lidar": 0, "imu": 0}
        self.dropped: dict[str, int] = {}
        self.last_age_ns: dict[str, int] = {}

    @property
    def fault(self) -> str:
        return self._guard.fault or (self._active.fault if self._active else "")

    @property
    def offset_ns(self) -> int | None:
        return self._active.offset_ns if self._active else None

    @property
    def active(self) -> bool:
        return self._active is not None

    def _reset_window(self):
        self._warmup_started_ns = None
        self._last_good.clear()
        self._imus.clear()
        self._counts = {"lidar": 0, "imu": 0}

    def _drop(self, reason: str):
        self.dropped[reason] = self.dropped.get(reason, 0) + 1
        self._reset_window()

    def _tick(self, ros_ns: int, mono_ns: int) -> bool:
        if not self._guard._check_clock(ros_ns, mono_ns):
            return False
        if self._started_ns is None:
            self._started_ns = mono_ns
        if mono_ns - self._started_ns >= self.deadline_ns:
            ages = {name: round(value / NS, 6) for name, value in self.last_age_ns.items()}
            return self._guard._fail(
                f"Sensor startup timed out after {self.deadline_ns / NS:g}s; "
                f"received={self.received}, dropped={self.dropped}, last_age_sec={ages}. "
                "Need fresh advancing LiDAR/IMU stamps in the ROS epoch; "
                "automatic epoch rebasing is unsupported")
        # Incoming packets must each pass source-age checks. During settling,
        # a previous scan aging while its successor arrives is not a source
        # error; only a receipt gap breaks continuity. Handover rechecks the
        # complete retained batch against the current ROS time.
        if any(mono_ns - item.mono_ns > self._guard.timeout_ns
               for item in self._last_good.values()):
            self._drop("stream_gap")
        return True

    def accept(self, sample: Sample) -> list[AlignedSample]:
        if self.fault:
            return []
        if self._active is not None:
            return self._active.accept(sample)
        if not self._tick(sample.ros_ns, sample.mono_ns):
            return []
        if sample.stream not in self.received:
            self._guard._fail("Unknown sensor stream")
            return []
        self.received[sample.stream] += 1
        age = sample.ros_ns - sample.source_ns
        self.last_age_ns[sample.stream] = age
        if sample.source_ns <= 0 or sample.source_ns // NS > 2_147_483_647:
            self._drop(f"{sample.stream}_invalid_stamp")
            return []
        if (sample.stream == "lidar" and
                (sample.timebase_ns is None or sample.timebase_ns <= 0 or
                 abs(sample.timebase_ns - sample.source_ns) > self._guard.timebase_tolerance_ns)):
            self._guard._fail("LiDAR timebase does not match first-point header stamp")
            return []
        if sample.stream == "imu" and sample.timebase_ns is not None:
            self._guard._fail("IMU packet unexpectedly has a LiDAR timebase")
            return []
        if age > self._guard.max_age_ns or age < -self._guard.max_future_ns:
            self._drop(f"{sample.stream}_{'stale' if age > 0 else 'future'}")
            return []
        previous = self._last_source.get(sample.stream)
        if previous is not None and sample.source_ns <= previous:
            self._drop(f"{sample.stream}_duplicate_or_reordered")
            return []
        self._last_source[sample.stream] = sample.source_ns
        self._last_good[sample.stream] = sample
        self._counts[sample.stream] += 1
        if sample.stream == "imu":
            self._imus.append(sample)
        while self._imus and (len(self._imus) > self._guard.queue_size or
                              sample.ros_ns - self._imus[0].source_ns > self._guard.max_age_ns):
            self._imus.popleft()
        if set(self._last_good) != {"lidar", "imu"}:
            return []
        if self._warmup_started_ns is None:
            self._warmup_started_ns = sample.mono_ns
        if (sample.stream != "lidar" or
                sample.mono_ns - self._warmup_started_ns < self.warmup_ns or
                any(self._counts[name] < count for name, count in self.minimum.items())):
            return []
        return self._handover(sample.ros_ns, sample.mono_ns)

    def _handover(self, ros_ns: int, mono_ns: int) -> list[AlignedSample]:
        lidar = self._last_good["lidar"]
        imus = list(self._imus)
        before = [i for i, item in enumerate(imus) if item.source_ns <= lidar.source_ns]
        if not before or imus[-1].source_ns < lidar.source_ns:
            return []  # Wait for an IMU prefix spanning the latest scan start.
        candidates = imus[before[-1]:] + [lidar]
        if any(not -self._guard.max_future_ns <= ros_ns - item.source_ns <= self._guard.max_age_ns
               for item in candidates):
            self._drop("release_expired")
            return []
        # Replay receipt order into a fresh strict clock. Sorting by sensor
        # stamp here would move its receipt clock backwards for delayed scans.
        candidates.sort(key=lambda item: item.mono_ns)
        strict = SensorClock(**self._options)
        output = []
        for item in candidates:
            output.extend(strict.accept(item))
            if strict.fault:
                self._guard._fail("Startup handover failed: " + strict.fault)
                return []
        if not strict.healthy(ros_ns, mono_ns):
            self._guard._fail("Startup handover failed: " + (strict.fault or "streams not fresh"))
            return []
        self._active = strict
        self._reset_window()
        return output

    def healthy(self, ros_ns: int, mono_ns: int) -> bool:
        if self.fault:
            return False
        if self._active is not None:
            return self._active.healthy(ros_ns, mono_ns)
        self._tick(ros_ns, mono_ns)
        return False

    def reject_payload(self, reason: str):
        """Malformed serialized input is a latched fault in every phase."""
        self._guard._fail(reason)


def aligned_message(aligned: AlignedSample):
    """Pass raw CDR bytes unchanged; retain typed compatibility for callers.

    A CustomMsg contains thousands of points. Deep-copying that array on every
    scan adds avoidable latency; rclpy.publish serializes the message before
    returning, and neither this node nor its callbacks mutate the shared points
    or IMU vectors. The input header and stamp remain unchanged.
    """
    original = aligned.sample.payload
    if isinstance(original, bytes):
        if (aligned.stamp_ns != aligned.sample.source_ns or
                aligned.timebase_ns != aligned.sample.timebase_ns):
            raise ValueError("Raw serialized passthrough requires zero timestamp offset")
        return original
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
                        "preinit_queue_size": 256, "timebase_tolerance_ns": 1000,
                        "startup_warmup_sec": 1.0, "startup_timeout_sec": 10.0,
                        "startup_min_lidar": 3, "startup_min_imu": 5}
            params = {name: self.declare_parameter(name, value).value
                      for name, value in defaults.items()}
            self.clock_alignment = StartupSensorClock(**params)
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
                                     lambda msg: self.receive("lidar", msg), qos_profile_sensor_data,
                                     raw=True)
            self.create_subscription(Imu, "/louti/raw/imu",
                                     lambda msg: self.receive("imu", msg), qos_profile_sensor_data,
                                     raw=True)
            self.create_timer(1.0 / heartbeat_hz, self.heartbeat)
            self.reported_fault = ""
            self.status.publish(Bool(data=False))
            self.get_logger().info("RAW_CDR_PASSTHROUGH: raw CDR passthrough 已启用; LiDAR + IMU, zero offset, no Python point conversion")
            self.get_logger().info(
                f"SENSOR_RECEIPT_WATCHDOG: 收包间隔门限={params['stream_timeout_sec']:.3f}s；"
                f"到达时源龄门限={params['max_age_sec']:.3f}s；保持原始时间戳，不重复判定缓存帧过期")
            self.get_logger().info("Waiting for fresh LiDAR/IMU startup data; sensor output is gated")

        def receive(self, stream, msg):
            now_ros = self.get_clock().now().nanoseconds
            now_mono = time.monotonic_ns()
            try:
                stamp, timebase = serialized_sensor_stamp(msg, stream)
            except ValueError as exc:
                self.clock_alignment.reject_payload(f"Invalid serialized {stream}: {exc}")
                self.report_fault()
                return
            sample = Sample(stream, stamp, now_ros, now_mono, timebase, msg)
            was_active = self.clock_alignment.active
            for aligned in self.clock_alignment.accept(sample):
                self.outputs[aligned.sample.stream].publish(aligned_message(aligned))
            if not was_active and self.clock_alignment.active:
                self.get_logger().info("Sensor startup settled; preserving source timestamps with zero offset")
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
