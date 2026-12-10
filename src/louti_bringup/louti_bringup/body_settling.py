"""Bounded first-start odometry settling; no ROS or timestamp rewriting."""
import math


class BodySettling:
    def __init__(self, *, max_age=.3, max_future=.1, settle_seconds=1.,
                 min_samples=20, startup_timeout=15.):
        values = (max_age, max_future, settle_seconds, startup_timeout)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('Body settling durations must be positive and finite')
        if (startup_timeout <= settle_seconds or isinstance(min_samples, bool) or
                not isinstance(min_samples, int) or min_samples < 1):
            raise ValueError('Invalid body settling sample count or startup deadline')
        self.max_age, self.max_future = max_age, max_future
        self.settle_seconds, self.min_samples = settle_seconds, min_samples
        self.startup_timeout = startup_timeout
        self.started = self.window_started = None
        self.last_stamp = self.last_receipt = None
        self._source_watermark = None
        self._last_clock = None
        self.good = self.generation = self.received = self.dropped = 0
        self.ready = False
        self.ever_ready = False
        self.fault = ''
        self.reason = 'waiting for first LIO odometry'
        self.last_age = None

    def _fail(self, reason):
        self.fault = self.fault or reason
        self.ready = False
        return False

    def _reset(self, reason):
        self.window_started = self.last_stamp = self.last_receipt = None
        self.good = 0
        self.ready = False
        self.generation += 1
        self.reason = reason

    def _reject(self, reason):
        self.dropped += 1
        self._reset(reason)
        return False

    def _deadline(self, now):
        if self.fault:
            return False
        if not self.ever_ready and self.started is not None and now - self.started >= self.startup_timeout:
            return self._fail(
                f'LIO startup did not settle within {self.startup_timeout:g}s; '
                f'received={self.received}, dropped={self.dropped}, '
                f'last_age_sec={self.last_age}, last_reason={self.reason}')
        return True

    def _check_clock(self, ros_now, mono_now):
        if not all(math.isfinite(value) for value in (ros_now, mono_now)):
            return self._fail('Invalid body receipt clock')
        if self._last_clock is not None:
            ros, mono = self._last_clock
            if mono_now < mono or abs((ros_now-ros)-(mono_now-mono)) > .25:
                return self._fail('Body ROS clock jumped relative to monotonic time')
        self._last_clock = ros_now, mono_now
        return not self.fault

    def observe(self, stamp, ros_now, mono_now, clock_ready):
        """True means this sample is fresh; ready separately gates publication."""
        if not all(math.isfinite(value) for value in (stamp, ros_now, mono_now)) or stamp <= 0:
            return self._fail('Invalid LIO timestamp')
        if not self._check_clock(ros_now, mono_now):
            return False
        if self.started is None:
            self.started = mono_now
        self.received += 1
        if not self._deadline(mono_now):
            return False
        if self._source_watermark is not None and stamp <= self._source_watermark:
            return self._fail('LIO timestamp reset or out-of-order sample')
        self.last_age = ros_now - stamp
        if not -self.max_future <= self.last_age <= self.max_age:
            return self._reject(f'LIO odometry clock is stale or in the future; '
                                f'age={self.last_age:.3f}s, limit={self.max_age:.3f}s')
        if not clock_ready:
            return self._reject('Waiting for a fresh valid sensor clock')
        if self.last_receipt is not None:
            elapsed = mono_now - self.last_receipt
            if elapsed < 0:
                return self._fail('Body odometry monotonic receipt clock moved backwards')
            # The incoming pose has already passed its own source-age check.
            # Re-aging the replaced pose here reset the settling window on
            # every 10 Hz update near the age limit, despite fresh arrivals.
            # Keep actual receipt/source sequence gaps and heartbeat expiry.
            if elapsed > self.max_age or stamp - self.last_stamp > self.max_age:
                self._reset('LIO odometry gap; waiting for fresh consecutive samples')
        if self.window_started is None:
            self.window_started = mono_now
        self.last_stamp, self.last_receipt = stamp, mono_now
        self._source_watermark = stamp
        self.good += 1
        if self.good >= self.min_samples and mono_now - self.window_started >= self.settle_seconds:
            self.ready = True
            self.ever_ready = True
        self.reason = 'ready' if self.ready else 'waiting for consecutive fresh LIO odometry'
        return True

    def healthy(self, ros_now, mono_now, clock_ready):
        if (not self._check_clock(ros_now, mono_now) or
                not self._deadline(mono_now) or self.last_receipt is None):
            return False
        if not clock_ready:
            return self._reject('Sensor clock is invalid or its heartbeat is stale')
        age = ros_now - self.last_stamp
        if not -self.max_future <= age <= self.max_age:
            return self._reject(f'LIO odometry source became stale or future; '
                                f'age={age:.3f}s, limit={self.max_age:.3f}s')
        if not 0 <= mono_now - self.last_receipt <= self.max_age:
            return self._reject(f'LIO odometry stream timed out; '
                                f'receipt_age={mono_now-self.last_receipt:.3f}s, limit={self.max_age:.3f}s')
        return self.ready
