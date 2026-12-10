"""Pure, fail-closed command gate. No ROS or robot side effects in this module."""

from dataclasses import dataclass
import math

GATE_STATUS_PERIOD = .10
GATE_HEARTBEAT_TIMEOUT = .50


def gate_heartbeat_problem(armed, received, now, status=None, status_received=-math.inf):
    """Mission-side observation only; the gate's command watchdog is separate."""
    age = now-received
    if not math.isfinite(age) or not 0 <= age <= GATE_HEARTBEAT_TIMEOUT:
        age_text = f'{age:.3f}s' if math.isfinite(age) else '尚未收到'
        return f'运动门控心跳过期：接收间隔 {age_text}，门限 {GATE_HEARTBEAT_TIMEOUT:.3f}s'
    if not armed:
        detail = ''
        if isinstance(status, dict) and 0 <= now-status_received <= GATE_HEARTBEAT_TIMEOUT:
            stop = status.get('last_stop')
            if status.get('armed') is False:
                detail = str(stop.get('reason', '')) if isinstance(stop, dict) else ''
                detail = detail or str(status.get('reason', ''))
        return '运动门控已明确停用'+('：'+detail if detail else '；等待门控停车原因')
    return ''


@dataclass(frozen=True)
class Limits:
    odom_timeout: float = 0.30
    cloud_timeout: float = 0.50
    command_timeout: float = 0.25
    validity_timeout: float = 0.50
    max_vx: float = 0.20
    max_vy: float = 0.08
    max_yaw: float = 0.35
    max_linear_accel: float = 0.30
    max_yaw_accel: float = 0.60

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class Actuation:
    kind: str
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0


def fresh_header(stamp: float, ros_now: float, max_age: float, future_tolerance: float) -> bool:
    """Receipt-time freshness is checked separately by SafetyGate."""
    return (all(math.isfinite(v) for v in (stamp, ros_now, max_age, future_tolerance))
            and stamp > 0 and -future_tolerance <= ros_now - stamp <= max_age)


class SafetyGate:
    """State machine with explicit rearming after every fault.

    Timestamps passed here must share a monotonic clock. An old command used
    for preflight is never replayed after arm. StopMove is only requested after
    this gate has acquired ownership through a successful explicit arm call.
    """

    SENSOR_NAMES = ("odom", "cloud", "localization", "route")

    def __init__(self, limits: Limits | None = None):
        self.limits = limits or Limits()
        self.armed = False
        self.reason = "startup: disarmed"
        self.samples = {}
        self.command = None
        self.command_seq = 0
        self.arm_seq = 0
        self.arm_time = None
        self.last_step = None
        self.last_output = (0.0, 0.0, 0.0)
        self.pending_stops = 0
        self.stop_sequence = 0
        self.last_stop = None

    @staticmethod
    def _valid_time(now):
        return isinstance(now, (float, int)) and not isinstance(now, bool) and math.isfinite(now)

    def update_sensor(self, name, now, valid=True):
        if name not in self.SENSOR_NAMES:
            raise ValueError(f"Unknown input: {name}")
        valid = bool(valid) and self._valid_time(now)
        self.samples[name] = (now, valid)
        if not valid and self.armed:
            self.disarm(f"invalid {name}")

    def update_command(self, now, vx, vy, yaw, valid=True):
        self.command_seq += 1
        valid = (bool(valid) and self._valid_time(now)
                 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                         and math.isfinite(v) for v in (vx, vy, yaw)))
        self.command = (now, valid, (vx, vy, yaw))
        if not valid and self.armed:
            self.disarm("invalid command")

    def blocking_reason(self, now, conflict_reason="", include_command=True):
        if not self._valid_time(now):
            return "invalid monotonic clock"
        if conflict_reason:
            return conflict_reason
        timeouts = {"odom": self.limits.odom_timeout, "cloud": self.limits.cloud_timeout,
                    "localization": self.limits.validity_timeout,
                    "route": self.limits.validity_timeout}
        for name in self.SENSOR_NAMES:
            sample = self.samples.get(name)
            if sample is None:
                return f"missing {name}"
            received, valid = sample
            if not valid:
                return f"invalid {name}"
            age = now - received
            if age < 0 or age > timeouts[name]:
                return f"stale {name}"
        if include_command:
            if self.command is None:
                return "missing command"
            received, valid, _ = self.command
            if not valid:
                return "invalid command"
            age = now - received
            if age < 0 or age > self.limits.command_timeout:
                return "stale command"
        return ""

    def arm(self, now, conflict_reason=""):
        if self.armed:
            return False, "already armed; disarm before requesting a new arm"
        if self.pending_stops:
            return False, "stop sequence pending"
        reason = self.blocking_reason(now, conflict_reason)
        if reason:
            self.reason = f"arm rejected: {reason}"
            return False, self.reason
        self.armed = True
        self.arm_seq = self.command_seq
        self.arm_time = now
        self.last_step = now
        self.last_output = (0.0, 0.0, 0.0)
        self.reason = "armed: waiting for a new command"
        self.last_stop = None
        return True, self.reason

    def disarm(self, reason="operator disarmed"):
        if self.armed:
            self.pending_stops = 3
            self.stop_sequence += 1
            # Preserve the FIRST armed -> disarmed cause. Subsequent mission
            # cleanup/invalid-route/operator-disarm must not erase it.
            self.last_stop = dict(sequence=self.stop_sequence, reason=str(reason),
                                  command=self.command, samples=dict(self.samples))
        self.armed = False
        self.command = None
        self.last_output = (0.0, 0.0, 0.0)
        self.last_step = None
        self.reason = reason

    def step(self, now, conflict_reason=""):
        if self.armed:
            reason = self.blocking_reason(now, conflict_reason, include_command=False)
            if not reason and self.last_step is not None and now < self.last_step:
                reason = "monotonic clock moved backwards"
            if not reason:
                if self.command_seq <= self.arm_seq:
                    if not self._valid_time(now) or now - self.arm_time > self.limits.command_timeout:
                        reason = "no new command after arm"
                else:
                    reason = self.blocking_reason(now, include_command=True)
            if reason:
                self.disarm(reason)
        if not self.armed:
            if self.pending_stops:
                self.pending_stops -= 1
                return Actuation("stop")
            return None
        if self.command_seq <= self.arm_seq:
            self.last_step = now
            return Actuation("stop")

        # Time slips cannot create a large one-step acceleration jump.
        dt = min(0.1, max(0.0, now - self.last_step))
        self.last_step = now
        raw = self.command[2]
        # A planner stop must never become a slowly decelerating motion.
        if all(abs(v) < 1e-9 for v in raw):
            self.last_output = (0.0, 0.0, 0.0)
            self.reason = "armed: planner requested stop"
            return Actuation("stop")
        caps = (self.limits.max_vx, self.limits.max_vy, self.limits.max_yaw)
        accel = (self.limits.max_linear_accel, self.limits.max_linear_accel,
                 self.limits.max_yaw_accel)
        target = tuple(max(-cap, min(cap, val)) for val, cap in zip(raw, caps))
        output = tuple(0.0 if abs(val) < 1e-9 else max(old - a * dt, min(old + a * dt, val))
                       for old, val, a in zip(self.last_output, target, accel))
        self.last_output = output
        self.reason = "armed"
        return Actuation("move", *output)
