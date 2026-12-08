"""Validated project-local configuration for launch files."""
import math
from pathlib import Path
import yaml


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
