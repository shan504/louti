"""Shared bounded source-age budgets; never rebase sensor timestamps."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SensorTiming:
    odom: float = .30
    cloud: float = .50
    map_cloud: float = .55


def sensor_timing(profile='mapping'):
    if profile == 'replay':
        # 10 Hz replay needs room for scan processing and one scan interval.
        # Cloud decoding/obstacle checking runs at 5 Hz. Command/permission
        # watchdogs and the 0.1 s future tolerance remain independent.
        return SensorTiming(odom=.50, cloud=.70, map_cloud=.70)
    if profile in ('mapping', 'patrol'):
        return SensorTiming()
    raise ValueError('Unknown sensor timing profile: '+str(profile))


def odometry_problem(source_age, receipt_age, limit):
    if not -.1 <= source_age <= limit:
        return f'里程计源时间超限：age={source_age:.3f}s，允许 -0.100～{limit:.3f}s'
    if not 0 <= receipt_age <= limit:
        return f'里程计接收中断：间隔={receipt_age:.3f}s，限制={limit:.3f}s'
    return ''
