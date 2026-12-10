#!/usr/bin/env python3
"""Prepare a saved Elevator-LIO run for independent multi-floor patrol."""
import argparse
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.patrol_map import (build_graph, detect_floors, load_calibration, load_cloud_archive,
                                    load_trajectory, write_map)


def prepare(run, name, root=ROOT, floor_body_z=None, max_frames=1200):
    root = Path(root).resolve()
    run = Path(run).expanduser().resolve(strict=True)
    allowed = root / 'runtime/elevator'
    if allowed not in run.parents or not run.is_dir():
        raise ValueError('Source run must be inside this indoor repository runtime/elevator; farm inputs are not accepted')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
        raise ValueError('Map name must be 1–64 letters, digits, underscore or hyphen')
    output = root / 'runtime/patrol/maps' / name
    for path in (output, *output.parents):
        if path == root:
            break
        if path.is_symlink():
            raise ValueError('Map output must not follow symlinks')
    if output.exists():
        raise ValueError('Map name already exists; choose a new name')
    config = yaml.safe_load((root / 'config/local/robot.yaml').read_text())
    body_height = float(config['body_height_m'])
    if not .15 <= body_height <= .7:
        raise ValueError('Imported body height is invalid')
    print('Reading actual saved body trajectory and calibration…', flush=True)
    trajectory, quaternions, stamps, trajectory_source = load_trajectory(run)
    print('Reading saved world point-cloud frames (bounded sampling)…', flush=True)
    cloud, source = load_cloud_archive(run, max_frames=max_frames)
    floors = detect_floors(cloud, trajectory, body_height, floor_body_z)
    for floor in floors:
        print(f"{floor['id']} {floor['label']}: measured ground Z={floor['z']:.3f}, body Z={floor['body_z']:.3f}", flush=True)
    print('Building observed floor cells and surveyed three-dimensional stair links…', flush=True)
    nodes, edges, node_floor = build_graph(cloud, trajectory, floors)
    metadata = write_map(output, cloud, trajectory, quaternions, floors, nodes, edges, node_floor,
        {'name': name, 'source_run': str(run.relative_to(root)), 'source_frame': 'louti_world',
         'trajectory_source': trajectory_source, 'source_time_range': [float(stamps[0]), float(stamps[-1])],
         'initial_nominal_body_height': body_height, 'calibration': load_calibration(run), **source})
    print(f'Prepared map: {output}\nMap ID: {metadata["map_id"]}\nNo robot movement was started.', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--floor-body-z', type=float, action='append', help='Override detected stable body levels; repeat per floor')
    parser.add_argument('--max-frames', type=int, default=1200)
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 20000:
        parser.error('--max-frames must be in 1..20000')
    try:
        prepare(args.run, args.name, args.root, args.floor_body_z, args.max_frames)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f'Map preparation failed: {exc}\n')


if __name__ == '__main__':
    main()
