#!/usr/bin/env python3
"""Read existing calibration/driver JSON and make independent indoor copies."""
import argparse
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import sys


def validate_mount(data):
    if 'transform' in data:
        parent,child=data['header']['frame_id'],data['child_frame_id']
        xyz=[data['transform']['translation'][x] for x in 'xyz']
        q=[data['transform']['rotation'][x] for x in 'xyzw']
    else:
        parent,child=data['parent'],data['child']
        xyz,q=data['xyz'],data['xyzw']
    if parent.lstrip('/') != 'base_link' or child.lstrip('/') in ('','base_link','map','odom'):
        raise ValueError('Need base_link <- actual LiDAR mount calibration')
    if len(xyz)!=3 or len(q)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in xyz+q):
        raise ValueError('Mount must contain finite xyz metres and xyzw quaternion')
    if sum(v*v for v in xyz)>1 or abs(math.sqrt(sum(v*v for v in q))-1)>.01:
        raise ValueError('Invalid mount units or quaternion')


def validate_livox(data):
    rows=data.get('lidar_configs')
    if not isinstance(rows,list) or len(rows)!=1:
        raise ValueError('Exactly one physical MID360S is supported')
    ipaddress.IPv4Address(rows[0]['ip'])
    if 'Mid360s' not in data:
        raise ValueError('Expected actual MID360S configuration key Mid360s; MID360 is not interchangeable')
    raw=rows[0].get('extrinsic_parameter',{})
    for key in ('roll','pitch','yaw','x','y','z'):
        value=raw.get(key,0)
        if type(value) not in (int,float) or not math.isfinite(value) or value != 0:
            raise ValueError('Driver extrinsic must be identity; do not apply mount twice')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--body-from-lidar',required=True,type=Path)
    ap.add_argument('--livox-config',required=True,type=Path)
    ap.add_argument('--network-interface',required=True)
    ap.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'config/local')
    args=ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.:-]+',args.network_interface):
        ap.error('Invalid network interface')
    root=Path(__file__).resolve().parents[1]
    expected=root/'config/local'
    if args.output_dir.resolve()!=expected.resolve() or expected.is_symlink() or (root/'config').is_symlink():
        ap.error('Output must be this repository config/local, with no symlink')
    inputs=[args.body_from_lidar,args.livox_config]
    content=[p.read_bytes() for p in inputs]
    mount,livox=map(json.loads,content)
    validate_mount(mount)
    validate_livox(livox)
    expected.mkdir(parents=True,exist_ok=True)
    names=['body_from_lidar.json','livox.json','robot.yaml','import_receipt.json','cyclonedds.xml']
    if any((expected/n).exists() or (expected/n).is_symlink() for n in names):
        ap.error('Indoor config already exists; inspect it before replacing. No files changed.')
    robot={
        'schema':1,'network_interface':args.network_interface,
        'body_from_lidar_file':'/project-config/local/body_from_lidar.json',
        'livox_config_file':'/project-config/local/livox.json',
        'fastlio_config_file':'/project-config/fastlio.yaml',
        'max_vx':.20,'max_vy':.08,'max_yaw':.35,
        'corridor_radius_m':.20,'start_tolerance_m':.30,
        'body_height_m':.40,
    }
    receipt={'schema':1,'source_sha256':[hashlib.sha256(b).hexdigest() for b in content],
             'note':'Source files were only read. IP/extrinsic values copied without rewriting installed files.'}
    docs=[mount,livox,robot,receipt]
    for name,doc in zip(names,docs):
        with (expected/name).open('x') as stream:
            json.dump(doc,stream,indent=2,ensure_ascii=False,allow_nan=False)
            stream.write('\n')
    (expected/'cyclonedds.xml').write_text(
        '<CycloneDDS><Domain id="any"><General><Interfaces><NetworkInterface name="'
        + args.network_interface + '"/></Interfaces></General></Domain></CycloneDDS>\n')
    # JSON is a YAML subset: robot.yaml intentionally needs no host PyYAML.
    print('Created independent config/local hardware profile. Inspect it, then scripts/louti doctor.')


if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        sys.exit(str(exc))
