"""Validated project-local configuration for launch files."""
import math
from pathlib import Path
import yaml


def replay_collision_checks(mode='checked', execution_mode='replay'):
    """Explicit operator-selected replay policy; not a localization override."""
    if execution_mode not in ('mapping', 'patrol', 'replay'):
        raise ValueError('Unknown execution mode')
    if mode not in ('checked', 'supervised') or (mode == 'supervised' and execution_mode != 'replay'):
        raise ValueError('Supervised collision mode is replay-only and must be explicit')
    return mode == 'checked'


def motion_profile(config, profile):
    """Apply the indoor replay speed to both follower and actuator gate."""
    if profile not in ('mapping', 'patrol', 'replay'):
        raise ValueError('Unknown indoor motion profile')
    result = dict(config)
    if profile == 'replay':
        speed = result.get('replay_max_vx', .30)
        corridor = result.get('replay_corridor_radius_m', .30)
        if type(speed) not in (int, float) or not math.isfinite(speed) or not 0 < speed <= .5:
            raise ValueError('Invalid replay_max_vx')
        result['max_vx'] = float(speed)
        if type(corridor) not in (int, float) or not math.isfinite(corridor) or not .05 <= corridor <= .4:
            raise ValueError('Invalid replay_corridor_radius_m')
        result['corridor_radius_m'] = float(corridor)
    return result


def patrol_collision_radius(route):
    """Keep physical body clearance separate from additional obstacle padding."""
    keys = ('footprint_radius_m', 'obstacle_inflation_m')
    if not any(key in route for key in keys):
        return .25  # Previously prepared execution files retain their policy.
    radius, padding = (route.get(key) for key in keys)
    if (type(radius) not in (int, float) or type(padding) not in (int, float)
            or not math.isfinite(radius) or not math.isfinite(padding)
            or not .15 <= radius <= .4 or not 0 <= padding <= .1):
        raise ValueError('Invalid physical footprint or extra obstacle inflation')
    return float(radius + padding)


def robot_config(path):
    data=yaml.safe_load(Path(path).read_text())
    if not isinstance(data,dict) or data.get('schema')!=1:
        raise ValueError('Import the actual hardware config using scripts/import_hardware.py')
    for key in ('body_from_lidar_file','livox_config_file','fastlio_config_file'):
        if not isinstance(data.get(key),str) or not Path(data[key]).is_file():
            raise ValueError('Missing actual hardware file: '+key)
    for key, upper in [('max_vx',.5),('max_vy',.2),('max_yaw',.8),('body_height_m',.7),('corridor_radius_m',.4),('start_tolerance_m',.5)]:
        value=data.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<=upper:
            raise ValueError('Invalid indoor limit: '+key)
        data[key]=float(value)
    return data
