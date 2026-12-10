#!/usr/bin/env python3
"""Read-only compact report of floor extraction versus saved survey support."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.patrol_map import PatrolMap


def rounded(value):
    return np.round(np.asarray(value, float), 3).tolist()


def bounds(points):
    return [rounded(points[:, :2].min(axis=0)), rounded(points[:, :2].max(axis=0))] if len(points) else None


def height_bands(points, body_z, trace):
    if not len(points):
        return []
    bins = np.floor((points[:, 2] - (body_z-.75)) / .04).astype(int)
    counts = np.bincount(bins, minlength=15)
    result = []
    for band in np.argsort(counts)[::-1][:5]:
        patch = points[bins == band]
        if not len(patch):
            continue
        support = cKDTree(patch[:, :2]).query(trace[:, :2], workers=1)[0] if len(trace) else np.empty(0)
        result.append({'z': round(float(np.median(patch[:, 2])), 3), 'points': len(patch),
                       'xy_cells_15cm': len(np.unique(np.floor(patch[:, :2]/.15), axis=0)),
                       'near_trace_samples': int(np.count_nonzero(support <= .30)), 'xy_bounds': bounds(patch)})
    return result


def inspect_floor(saved, floor, point=None):
    body_z, ground_z = float(floor['body_z']), float(floor['z'])
    index = saved.floors.index(floor)
    nodes = saved.nodes[saved.node_floor == index]
    trace = saved.trajectory[np.abs(saved.trajectory[:, 2]-body_z) <= .15]
    trace = trace[::max(1, int(np.ceil(len(trace)/300)))]
    candidate = saved.cloud[(saved.cloud[:, 2] > body_z-.75) & (saved.cloud[:, 2] < body_z-.15)]
    local = candidate
    if len(trace) and len(candidate):
        local = candidate[cKDTree(trace[:, :2]).query(candidate[:, :2], workers=1)[0] <= .8]
    else:
        local = candidate[:0]
    distance = cKDTree(nodes[:, :2]).query(trace[:, :2], workers=1)[0] if len(nodes) and len(trace) else np.empty(0)
    report = {'id': floor['id'], 'ground_z': ground_z, 'body_z': body_z,
              'body_height': float(floor['body_height']), 'valid_goal_cells': len(nodes),
              'valid_xy_bounds': bounds(nodes), 'flat_trace_samples': len(trace), 'trace_xy_bounds': bounds(trace),
              'trace_to_goal_cell_xy_distance_min_median_max': rounded([distance.min(), np.median(distance), distance.max()]) if len(distance) else None,
              'global_ground_bands': height_bands(candidate, body_z, trace),
              'near_trace_ground_bands': height_bands(local, body_z, trace)}
    if point is not None:
        report['clicked_xy'] = list(point)
        if len(nodes):
            distances = np.linalg.norm(nodes[:, :2]-point, axis=1)
            closest = int(np.argmin(distances))
            report['nearest_valid_body_xyz'] = rounded(nodes[closest])
            report['nearest_valid_distance'] = round(float(distances[closest]), 3)
            report['goal_snap_limit_m'] = float(saved.max_goal_snap_m)
            report['within_goal_snap_limit'] = bool(distances[closest] <= saved.max_goal_snap_m)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', dest='map_dir', type=Path, default=Path('/patrol-map'))
    parser.add_argument('--floor', dest='floor_id')
    parser.add_argument('--point', nargs=2, type=float, metavar=('X', 'Y'))
    parser.add_argument('--compact', action='store_true', help='Print one compact JSON line for copying from SSH')
    args = parser.parse_args()
    saved = PatrolMap(args.map_dir)
    floors = [saved.floor(args.floor_id)] if args.floor_id else saved.floors
    print(json.dumps({'read_only': True, 'map_id': saved.map_id,
                      'source_run': saved.metadata.get('source_run'),
                      'cloud_voxel_m': saved.metadata.get('cloud_voxel_m'),
                      'floors': [inspect_floor(saved, floor, args.point) for floor in floors]},
                     ensure_ascii=False, indent=None if args.compact else 2))


if __name__ == '__main__':
    main()
