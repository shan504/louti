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
        self.good = self.generation = self.received = self.dropped = 0
        self.ready = False
        self.fault = ''
        self.reason = 'waiting for first FAST-LIO odometry'
        self.last_age = None

    def _fail(self, reason):
        self.fault = self.fault or reason
        return False

    def _reset(self, reason):
        self.window_started = self.last_stamp = self.last_receipt = None
        self.good = 0
        self.generation += 1
        self.reason = reason

    def _reject(self, reason):
        if self.ready:
            return self._fail(reason)
        self.dropped += 1
        self._reset(reason)
        return False

    def _deadline(self, now):
        if self.fault:
            return False
        if not self.ready and self.started is not None and now - self.started >= self.startup_timeout:
            return self._fail(
                f'FAST-LIO startup did not settle within {self.startup_timeout:g}s; '
                f'received={self.received}, dropped={self.dropped}, '
                f'last_age_sec={self.last_age}, last_reason={self.reason}')
        return True

    def observe(self, stamp, ros_now, mono_now, clock_ready):
        """True means this sample is fresh; ready separately gates publication."""
        if not all(math.isfinite(value) for value in (stamp, ros_now, mono_now)) or stamp <= 0:
            return self._fail('Invalid FAST-LIO timestamp')
        if self.started is None:
            self.started = mono_now
        self.received += 1
        if not self._deadline(mono_now):
            return False
        if self._source_watermark is not None and stamp <= self._source_watermark:
            return self._fail('FAST-LIO timestamp reset or out-of-order sample')
        self.last_age = ros_now - stamp
        if not -self.max_future <= self.last_age <= self.max_age:
            return self._reject('FAST-LIO odometry clock is stale or in the future')
        if not clock_ready:
            return self._reject('Waiting for a fresh valid sensor clock')
        if self.last_receipt is not None:
            elapsed = mono_now - self.last_receipt
            if elapsed < 0:
                return self._fail('Body odometry monotonic receipt clock moved backwards')
            if elapsed > self.max_age or ros_now - self.last_stamp > self.max_age:
                if self.ready:
                    return self._fail('FAST-LIO odometry stream or source timed out')
                self._reset('FAST-LIO startup odometry gap')
        if self.window_started is None:
            self.window_started = mono_now
        self.last_stamp, self.last_receipt = stamp, mono_now
        self._source_watermark = stamp
        self.good += 1
        if self.good >= self.min_samples and mono_now - self.window_started >= self.settle_seconds:
            self.ready = True
        self.reason = 'ready' if self.ready else 'waiting for consecutive fresh FAST-LIO odometry'
        return True

    def healthy(self, ros_now, mono_now, clock_ready):
        if not self._deadline(mono_now) or self.last_receipt is None:
            return False
        if not clock_ready:
            return self._reject('Sensor clock is invalid or its heartbeat is stale')
        age = ros_now - self.last_stamp
        if not -self.max_future <= age <= self.max_age:
            return self._reject('FAST-LIO odometry source became stale or future')
        if not 0 <= mono_now - self.last_receipt <= self.max_age:
            return self._reject('FAST-LIO odometry stream timed out')
        return self.ready
