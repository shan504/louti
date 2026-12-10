"""Shared bounded source-age budgets; never rebase sensor timestamps."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SensorTiming:
    odom: float = .30
    cloud: float = .50
    map_cloud: float = .55
    raw_stream_timeout: float = .50


def sensor_timing(profile='mapping'):
    if profile == 'replay':
        # Field replay repeatedly reached 0.528--0.535 s at the odom watchdog.
        # Budget 0.70 s for this observed processing latency + 10 Hz cadence;
        # cloud workers run at 5 Hz and have one additional 0.20 s interval.
        # This is a bounded project budget, not an upstream accuracy setting.
        # Raw stream/command/permission watchdogs and future tolerance stay
        # independent. Never substitute receipt time for the source stamp.
        # A field LiDAR receipt gap of .501 s tripped the old .50 s latch.
        # Allow .80 s between packets; incoming packet age is still checked.
        return SensorTiming(odom=.70, cloud=.90, map_cloud=.90, raw_stream_timeout=.80)
    if profile in ('mapping', 'patrol'):
        return SensorTiming()
    raise ValueError('Unknown sensor timing profile: '+str(profile))


def odometry_problem(source_age, receipt_age, limit):
    if not -.1 <= source_age <= limit:
        return f'里程计源时间超限：age={source_age:.3f}s，允许 -0.100～{limit:.3f}s'
    if not 0 <= receipt_age <= limit:
        return f'里程计接收中断：间隔={receipt_age:.3f}s，限制={limit:.3f}s'
    return ''
