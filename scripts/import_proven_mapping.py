#!/usr/bin/env python3
"""Copy installed, proven ROS1 configuration into this indoor checkout only."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'config/local'
NAMES = ('proven_mapping.yaml', 'proven_driver.launch', 'proven_driver_params.yaml',
         'proven_livox.json', 'proven_body_from_lidar.json', 'proven_cyclonedds.xml', 'proven_receipt.json')


def private_driver_logs(config):
    """Never let the independent SDK log into a path from the old configuration."""
    folder = ROOT / 'runtime/stairs/sdk_logs'
    folder.mkdir(parents=True, exist_ok=True)
    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get('log_config'), dict):
                value['log_config']['enable_log'] = False
            if 'log_path' in value:
                value['log_path'] = str(folder)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(config)
    return config


def check_executable(package, name):
    from roslib.packages import find_node
    if not any(os.access(path, os.X_OK) for path in (find_node(package, name) or [])):
        raise ValueError(f'Installed executable unavailable: {package}/{name}; no build or install attempted')


def network_check(config):
    sections = [v for k, v in config.items() if k.lower() == 'mid360s']
    if len(sections) != 1 or len(config.get('lidar_configs', [])) != 1:
        raise ValueError('Expected the proven single MID360S configuration')
    hosts = {row['host_ip'] for row in sections[0]['host_net_info']}
    if len(hosts) != 1:
        raise ValueError('MID360S requires one actual host IP')
    host, lidar = hosts.pop(), config['lidar_configs'][0]['ip']
    addresses = json.loads(subprocess.check_output(['ip', '-j', '-4', 'addr', 'show'], text=True))
    if not any(a.get('local') == host for dev in addresses for a in dev['addr_info']):
        raise ValueError(f'Configured MID360S host IP {host} is not assigned; no network settings changed')
    routes = json.loads(subprocess.check_output(['ip', '-j', '-4', 'route', 'get', lidar], text=True))
    if not routes or routes[0].get('prefsrc', routes[0].get('src')) != host or routes[0].get('gateway'):
        raise ValueError(f'MID360S route must reach {lidar} directly using {host}; no routes changed')
    raw = config['lidar_configs'][0].get('extrinsic_parameter', {})
    if any(not isinstance(raw.get(k, 0), (int, float)) or not math.isfinite(raw.get(k, 0))
           or abs(raw.get(k, 0)) > 1e-12 for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')):
        raise ValueError('Driver extrinsic must be identity before applying the actual body mount')


def import_config():
    LOCAL.mkdir(parents=True, exist_ok=True)
    existing = [name for name in NAMES if (LOCAL / name).exists()]
    if len(existing) == len(NAMES):
        config = json.loads((LOCAL / 'proven_livox.json').read_text())
        network_check(config)
        (LOCAL / 'proven_livox.json').write_text(json.dumps(private_driver_logs(config), indent=2) + '\n')
        return
    if existing:
        raise ValueError('Incomplete proven configuration exists; preserve/review it before importing again: ' + ', '.join(existing))
    import roslaunch
    from roslaunch.config import ROSLaunchConfig
    from roslaunch.xmlloader import XmlLoader
    launch = roslaunch.rlutil.resolve_launch_arguments(['livox_ros_driver2', 'msg_MID360s.launch'])[0]
    config = ROSLaunchConfig()
    XmlLoader().load(launch, config, verbose=False)
    drivers = [n for n in config.nodes if n.package == 'livox_ros_driver2']
    if len(drivers) != 1:
        raise ValueError('Installed driver launch must resolve exactly one Livox node')
    check_executable(drivers[0].package, drivers[0].type)
    for executable in ('lio_sam_imageProjection', 'lio_sam_featureExtraction', 'lio_sam_mapOptmization'):
        check_executable('lio_sam', executable)
    check_executable('imu_filter_madgwick', 'imu_filter_node')
    params = {name: param.value for name, param in config.params.items()}
    keys = [k for k in params if k.rstrip('/').endswith('/user_config_path')]
    if len(keys) != 1:
        raise ValueError('Installed launch must expose exactly one user_config_path')
    driver = Path(params[keys[0]]).resolve(strict=True)
    driver_doc = json.loads(driver.read_text())
    network_check(driver_doc)
    lio_share = Path(subprocess.check_output(['rospack', 'find', 'lio_sam'], text=True).strip())
    mapping = lio_share / 'config/paramsLivoxIMU.yaml'
    if not isinstance(yaml.safe_load(mapping.read_text()).get('lio_sam'), dict):
        raise ValueError('Expected /lio_sam parameters in installed paramsLivoxIMU.yaml')
    default_mount = LOCAL / 'body_from_lidar.json'
    if not default_mount.is_file():
        default_mount = Path.home() / '.config/go2/body_from_lidar.json'
    mount = Path(os.environ.get('GO2_BODY_FROM_LIDAR') or default_mount).expanduser().resolve(strict=True)
    calibration = json.loads(mount.read_text())
    if calibration.get('parent', '').lstrip('/') != 'base_link' or not calibration.get('child'):
        raise ValueError('Actual mount must contain base_link parent, physical LiDAR child, xyz and xyzw')
    xyz, quat = calibration.get('xyz', []), calibration.get('xyzw', [])
    if len(xyz) != 3 or len(quat) != 4 or not all(math.isfinite(x) for x in xyz + quat) or abs(sum(x*x for x in quat)-1) > .02:
        raise ValueError('Invalid actual mount translation/quaternion')
    default_dds = LOCAL / 'cyclonedds.xml'
    if not default_dds.is_file():
        default_dds = Path.home() / 'cyclonedds_ws/cyclonedds.xml'
    dds = Path(os.environ.get('GO2_DDS_FILE') or default_dds).expanduser().resolve(strict=True)
    ET.parse(dds)
    params[keys[0]] = str(LOCAL / 'proven_livox.json')
    node = drivers[0]
    tree = ET.Element('launch')
    ET.SubElement(tree, 'rosparam', command='load', file=str(LOCAL / 'proven_driver_params.yaml'))
    child = ET.SubElement(tree, 'node', pkg=node.package, type=node.type,
                         name=node.name, ns=node.namespace, args=node.args,
                         output='screen', required='true')
    for src, dst in node.remap_args:
        ET.SubElement(child, 'remap', **{'from': src, 'to': dst})
    for name, value in node.env_args:
        ET.SubElement(child, 'env', name=name, value=value)
    with tempfile.TemporaryDirectory(prefix='.proven-import-', dir=LOCAL) as directory:
        stage = Path(directory)
        for source, name in ((mapping, NAMES[0]),
                             (mount, 'proven_body_from_lidar.json'), (dds, 'proven_cyclonedds.xml')):
            shutil.copyfile(source, stage / name)
        (stage / 'proven_livox.json').write_text(json.dumps(private_driver_logs(driver_doc), indent=2) + '\n')
        (stage / 'proven_driver_params.yaml').write_text(yaml.safe_dump(params))
        ET.ElementTree(tree).write(stage / 'proven_driver.launch', encoding='unicode')
        (stage / 'proven_receipt.json').write_text(json.dumps({
            'mapping_source': str(mapping), 'driver_launch_source': str(launch),
            'driver_config_source': str(driver), 'mount_source': str(mount), 'dds_source': str(dds),
            'note': 'Sources read only; independent indoor copies; SDK logging disabled/private; no network changes'}, indent=2) + '\n')
        for name in NAMES:
            (stage / name).replace(LOCAL / name)
    print('Imported installed mapping configuration into ' + str(LOCAL))


if __name__ == '__main__':
    try:
        import_config()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
