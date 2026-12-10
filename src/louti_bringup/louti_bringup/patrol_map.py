"""Saved-map preparation and conservative, full-3D multi-floor routing.

The floor views are projections for selecting goals, not flattened navigation
maps. Horizontal edges require observed floor support and body clearance;
inter-floor edges come only from the saved, actually traversed body trajectory.
No robot commands are emitted by this module.
"""
import csv
import hashlib
import heapq
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree
import yaml

from .geometry import matrix_quaternion, transform

MAP_SCHEMA = 1
FRAME = 'louti_map'
GRID_RESOLUTION = .15
MAX_CLOUD_POINTS = 400000
MAX_NODES = 120000


def read_pcd(path):
    """Read PCL's ASCII/binary PCD, including padding/additional scalar fields.

    Elevator-LIO uses savePCDFileBinary. Compressed PCD is rejected explicitly,
    never interpreted as plain floats. The source file is never modified.
    """
    path = Path(path)
    header = {}
    with path.open('rb') as stream:
        for _ in range(64):
            raw = stream.readline(8193)
            if len(raw) > 8192 or not raw:
                raise ValueError(f'Invalid/truncated PCD header: {path}')
            try:
                line = raw.decode('ascii').strip().split()
            except UnicodeDecodeError as exc:
                raise ValueError(f'Invalid PCD header: {path}') from exc
            if not line or line[0].startswith('#'):
                continue
            header[line[0].upper()] = line[1:]
            if line[0].upper() == 'DATA':
                break
        else:
            raise ValueError(f'PCD header is too long: {path}')
        try:
            names = header['FIELDS']
            sizes = [int(v) for v in header['SIZE']]
            kinds = header['TYPE']
            counts = [int(v) for v in header.get('COUNT', ['1'] * len(names))]
            n = int(header['POINTS'][0])
            width, height = int(header['WIDTH'][0]), int(header['HEIGHT'][0])
            encoding = header['DATA'][0].lower()
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f'Incomplete PCD header: {path}') from exc
        if (not 0 <= n <= 5000000 or n != width * height or height < 1
                or not len(names) == len(sizes) == len(kinds) == len(counts)
                or len(set(names)) != len(names) or any(c <= 0 or c > 1024 for c in counts)):
            raise ValueError(f'Invalid PCD dimensions/fields: {path}')
        types = {('F', 4): '<f4', ('F', 8): '<f8', ('I', 1): 'i1', ('I', 2): '<i2',
                 ('I', 4): '<i4', ('U', 1): 'u1', ('U', 2): '<u2', ('U', 4): '<u4'}
        fields = []
        for name, size, kind, count in zip(names, sizes, kinds, counts):
            if (kind, size) not in types:
                raise ValueError(f'Unsupported PCD field type: {kind}/{size}')
            fields.append((name, types[kind, size], (count,)))
        for name in ('x', 'y', 'z'):
            if name not in names or counts[names.index(name)] != 1:
                raise ValueError(f'PCD requires scalar XYZ fields: {path}')
        if 'intensity' in names and counts[names.index('intensity')] != 1:
            raise ValueError('PCD intensity must be scalar')
        payload = stream.read()
    result = np.zeros((n, 4), dtype=np.float32)
    if encoding == 'binary':
        dtype = np.dtype(fields)
        if len(payload) != n * dtype.itemsize:
            raise ValueError(f'Incomplete binary PCD payload: {path}')
        rows = np.frombuffer(payload, dtype=dtype, count=n)
        for i, name in enumerate(('x', 'y', 'z', 'intensity')):
            if name in names:
                result[:, i] = rows[name][:, 0]
    elif encoding == 'ascii':
        try:
            values = np.fromstring(payload.decode('ascii'), sep=' ')
        except UnicodeDecodeError as exc:
            raise ValueError(f'Invalid ASCII PCD payload: {path}') from exc
        if values.size != n * sum(counts):
            raise ValueError(f'Incomplete ASCII PCD payload: {path}')
        values = values.reshape(n, sum(counts))
        offsets = np.cumsum([0] + counts[:-1])
        for i, name in enumerate(('x', 'y', 'z', 'intensity')):
            if name in names:
                result[:, i] = values[:, offsets[names.index(name)]]
    else:
        raise ValueError(f'Unsupported PCD encoding {encoding}; use saved Elevator binary scans')
    if n and not np.isfinite(result[:, :3]).all():
        result = result[np.isfinite(result[:, :3]).all(axis=1)]
    result[:, 3] = np.nan_to_num(result[:, 3])
    return result


def voxel_sample(points, voxel=.08):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError('Expected finite XYZI cloud')
    if not len(points):
        return points.copy()
    cells = np.floor(points[:, :3] / voxel).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(first)].copy()


def discover_clouds(run):
    root = Path(run) / 'pcd'
    if not root.is_dir():
        raise ValueError(f'Missing saved map directory: {root}')
    scans = sorted(p for p in root.glob('*/*.pcd') if re.fullmatch(r'\d+\.\d+\.pcd', p.name))
    if scans:
        return scans, 'processed world scan frames'
    merged = sorted(p for p in root.glob('*.pcd') if 'ikdtree' not in p.name)
    if len(merged) != 1:
        raise ValueError('No unambiguous world scan archive; expected pcd/<timestamp>/<source_stamp>.pcd')
    return merged, 'merged matched-point map (coarser than full saved scans)'


def load_cloud_archive(run, max_frames=1200, max_points=MAX_CLOUD_POINTS):
    paths, mode = discover_clouds(run)
    chosen = np.unique(np.linspace(0, len(paths)-1, min(len(paths), max_frames), dtype=int))
    cloud = np.empty((0, 4), np.float32)
    voxel = .06
    batch = []
    for number, i in enumerate(chosen):
        batch.append(read_pcd(paths[int(i)]))
        if len(batch) >= 12 or number == len(chosen)-1:
            cloud = voxel_sample(np.vstack([cloud, *batch]), voxel)
            batch = []
            while len(cloud) > max_points:
                voxel *= 1.25
                cloud = voxel_sample(cloud, voxel)
    if len(cloud) < 100:
        raise ValueError('Saved map has fewer than 100 usable points')
    return cloud, {'source': mode, 'source_files': len(paths), 'sampled_files': len(chosen),
                   'cloud_voxel_m': voxel, 'cloud_points': len(cloud)}


def load_calibration(run):
    run = Path(run)
    sensor_path = run / 'config/sensors/go2.yaml'
    if not sensor_path.is_file():
        raise ValueError('Missing saved run/config/sensors/go2.yaml calibration snapshot')
    sensor = yaml.safe_load(sensor_path.read_text())['offset']
    def rigid_from(name):
        t = np.eye(4)
        t[:3, :3] = np.asarray(sensor[name + '_R_' + ('lidar' if name == 'imu' else 'body')], float).reshape(3, 3)
        t[:3, 3] = np.asarray(sensor[name + '_t_' + ('lidar' if name == 'imu' else 'body')], float)
        if not np.isfinite(t).all() or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(t[:3, :3]) < .99:
            raise ValueError('Invalid saved sensor/body calibration')
        return t
    imu_lidar, lidar_body = rigid_from('imu'), rigid_from('lidar')
    return {'imu_from_lidar': imu_lidar.tolist(), 'lidar_from_body': lidar_body.tolist(),
            'imu_from_body': (imu_lidar @ lidar_body).tolist()}


def load_trajectory(run):
    run = Path(run)
    paths = sorted((run / 'logs').rglob('post_state.csv'))
    if len(paths) != 1:
        raise ValueError('Need exactly one saved logs/**/state/post_state.csv; a PCD alone cannot identify surveyed stairs')
    imu_body = np.asarray(load_calibration(run)['imu_from_body'])
    positions, orientations, stamps = [], [], []
    with paths[0].open() as stream:
        reader = csv.DictReader(stream)
        if not {'time', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'} <= set(reader.fieldnames or []):
            raise ValueError('Trajectory CSV does not contain the pinned Elevator pose columns')
        for line, row in enumerate(reader, 2):
            try:
                stamp = float(row['time'])
                xyz = [float(row[k]) for k in ('x', 'y', 'z')]
                xyz[2] += float(row.get('Ez', 0))
                pose = transform(xyz, [float(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]) @ imu_body
                if not np.isfinite(stamp) or stamp <= 0 or (stamps and stamp <= stamps[-1]):
                    raise ValueError('source times must increase')
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Invalid trajectory row {line}: {exc}') from exc
            positions.append(pose[:3, 3])
            orientations.append(matrix_quaternion(pose[:3, :3]))
            stamps.append(stamp)
    if len(positions) < 3:
        raise ValueError('Saved trajectory is too short')
    positions = np.asarray(positions)
    delta, dt = np.linalg.norm(np.diff(positions, axis=0), axis=1), np.diff(stamps)
    if np.any(delta > .10 + 2. * dt):
        raise ValueError('Saved trajectory contains a pose discontinuity; do not bridge it into a stair route')
    return positions, np.asarray(orientations), np.asarray(stamps), str(paths[0].relative_to(run))


def spatial_trajectory(points, spacing=.12):
    selected = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[selected[-1]]) >= spacing:
            selected.append(i)
    if selected[-1] != len(points)-1:
        selected.append(len(points)-1)
    return np.asarray(selected, dtype=int)


def _flat_body_levels(trajectory):
    points = trajectory[spatial_trajectory(trajectory)]
    candidates = []
    for i in range(2, len(points)-2):
        change = points[i+2] - points[i-2]
        if np.linalg.norm(change[:2]) >= .3 and abs(change[2]) <= .12 * np.linalg.norm(change[:2]):
            candidates.append(points[i, 2])
    # Stationary endpoints are legitimate floor candidates even when a very
    # short landing lacks enough horizontal travel to form a flat segment.
    candidates.extend([float(np.median(trajectory[:min(40, len(trajectory)), 2])),
                       float(np.median(trajectory[-min(40, len(trajectory)):, 2]))])
    if not candidates:
        raise ValueError('Cannot detect a stable floor level from the saved trajectory')
    ordered = sorted(candidates)
    clusters = [[ordered[0]]]
    for z in ordered[1:]:
        if z - np.median(clusters[-1]) <= .22:
            clusters[-1].append(z)
        else:
            clusters.append([z])
    levels = [float(np.median(group)) for group in clusters]
    # This project surveys two storeys. Intermediate stair landings stay graph
    # connectors rather than being mislabeled as another building floor.
    return [levels[0], levels[-1]] if levels[-1] - levels[0] > .8 else [float(np.median(candidates))]


def detect_floors(cloud, trajectory, body_height=.4, floor_body_z=None):
    levels = _flat_body_levels(trajectory) if floor_body_z is None else sorted(map(float, floor_body_z))
    if not levels or not np.isfinite(levels).all() or any(b-a < .5 for a, b in zip(levels, levels[1:])):
        raise ValueError('Floor body levels must be finite and at least 0.5 m apart')
    floors = []
    for index, body_z in enumerate(levels):
        if floors:
            floors.append(_floor_from_reference(cloud, trajectory, body_z,
                floors[0]['body_height'], f'floor_{index+1}',
                ('一楼', '二楼')[index] if index < 2 else f'{index+1}楼'))
            continue
        below = cloud[(cloud[:, 2] > body_z-.75) & (cloud[:, 2] < body_z-.15)]
        if len(below) < 30:
            raise ValueError(f'No measured ground beneath floor candidate body Z={body_z:.3f}')
        bins = np.floor((below[:, 2] - (body_z-.75)) / .04).astype(int)
        counts = np.bincount(bins, minlength=15)
        # Prefer measured support near the imported nominal body height, while
        # still letting the actual floor determine its final elevation.
        centres = body_z-.75 + (np.arange(len(counts))+.5)*.04
        score = counts / (1 + np.abs(centres - (body_z-body_height)) / .20)
        band = int(np.argmax(score))
        patch = below[bins == band]
        coverage = len(np.unique(np.floor(patch[:, :2] / .15), axis=0))
        if len(patch) < 30 or coverage < 20:
            raise ValueError(f'Insufficient ground coverage for floor at body Z={body_z:.3f}')
        ground = float(np.median(patch[:, 2]))
        floors.append({'id': f'floor_{index+1}', 'label': ('一楼', '二楼')[index] if index < 2 else f'{index+1}楼',
                       'z': ground, 'body_z': body_z, 'body_height': body_z-ground})
    return floors


def _floor_nodes(cloud, floor, radius=.22, resolution=GRID_RESOLUTION, obstacle_inflation_m=0.):
    ground_z, body_height = floor['z'], floor['body_height']
    support = cloud[np.abs(cloud[:, 2]-ground_z) <= .07, :3]
    if len(support) < 10:
        return np.empty((0, 3)), np.empty((0, 2), int)
    cells = np.unique(np.floor(support[:, :2] / resolution).astype(np.int64), axis=0)
    if len(cells) > MAX_NODES:
        raise ValueError('Floor grid exceeds bounded preparation budget')
    xy = (cells + .5) * resolution
    tree = cKDTree(support[:, :2])
    probes = np.array([[0., 0.], [radius, 0], [-radius, 0], [0, radius], [0, -radius],
                       [radius*.707, radius*.707], [radius*.707, -radius*.707],
                       [-radius*.707, radius*.707], [-radius*.707, -radius*.707]])
    distances, indices = tree.query((xy[:, None, :] + probes).reshape(-1, 2), workers=1)
    keep = (distances.reshape(-1, len(probes)) <= .13).all(axis=1)
    obstacles = cloud[(cloud[:, 2] > ground_z+.14) & (cloud[:, 2] < ground_z+body_height+.27), :2]
    if len(obstacles):
        keep &= cKDTree(obstacles).query(xy, workers=1)[0] > radius + obstacle_inflation_m
    z = support[indices.reshape(-1, len(probes))[:, 0], 2] + body_height
    return np.column_stack((xy[keep], z[keep])), cells[keep]


def _floor_from_reference(cloud, trajectory, body_z, reference_body_height,
                          floor_id, label, max_body_height_change=.12):
    """Select measured upper-floor support using the first floor's body height.

    Repeated returns from a lower stair tread must not dominate a global height
    histogram. Candidate planes must be near this floor's surveyed body poses,
    consistent with the observed standing clearance, and pass the SAME footprint
    and obstacle checks used by navigation. This does not manufacture free cells.
    """
    if not .15 <= reference_body_height <= .75 or not .02 <= max_body_height_change <= .12:
        raise ValueError('Observed reference body clearance is invalid')
    trace = np.asarray(trajectory)[np.abs(np.asarray(trajectory)[:, 2]-body_z) <= .15]
    if not len(trace):
        raise ValueError(f'{label}缺少对应高度的实测机身轨迹，不能自动修改地面高度')
    trace = trace[spatial_trajectory(trace, .15)]
    expected = body_z-reference_body_height
    candidate = cloud[(np.abs(cloud[:, 2]-expected) <= max_body_height_change) &
                      (cloud[:, 2] < body_z-.15) & (cloud[:, 2] > body_z-.75)]
    if len(candidate):
        candidate = candidate[cKDTree(trace[:, :2]).query(candidate[:, :2], workers=1)[0] <= .8]
    if len(candidate) < 30:
        raise ValueError(f'{label}轨迹附近没有与实测机身离地高度一致的地面，保留原地图')
    bins = np.floor(candidate[:, 2]/.04).astype(np.int64)
    choices = []
    used = set()
    for band in np.unique(bins):
        patch = candidate[bins == band]
        if len(patch) < 30 or len(np.unique(np.floor(patch[:, :2]/.15), axis=0)) < 20:
            continue
        ground = float(np.median(patch[:, 2]))
        key = round(ground/.005)
        if key in used:
            continue
        used.add(key)
        floor = {'id': floor_id, 'label': label, 'z': ground, 'body_z': float(body_z),
                 'body_height': float(body_z-ground)}
        nodes, _ = _floor_nodes(cloud, floor)
        if len(nodes) < 20:
            continue
        distance = cKDTree(nodes[:, :2]).query(trace[:, :2], workers=1)[0]
        covered = int(np.count_nonzero(distance <= .35))
        if covered < min(3, len(trace)):
            continue
        choices.append((covered, abs(floor['body_height']-reference_body_height), len(nodes), floor))
    if not choices:
        raise ValueError(f'{label}候选地面未通过原有脚底支撑和障碍净空检查，保留原地图')
    most_covered = max(item[0] for item in choices)
    supported = [item for item in choices if item[0] >= max(1, math.ceil(.9*most_covered))]
    supported.sort(key=lambda item: (item[1], -item[0], -item[2]))
    best = supported[0]
    for other in supported[1:]:
        if abs(other[3]['z']-best[3]['z']) > .10 and abs(other[1]-best[1]) < .03:
            raise ValueError(f'{label}存在两个无法区分的支撑平面，保留原地图并检查地面高度')
    result = best[3]
    result['ground_selection'] = {'method': 'measured first-floor clearance and local surveyed support',
        'reference_body_height': float(reference_body_height), 'allowed_height_change': float(max_body_height_change),
        'survey_samples': len(trace), 'supported_survey_samples': best[0], 'validated_floor_cells': best[2]}
    return result


def repair_floor_levels(saved_map, floor_ids=None, max_body_height_change=.12):
    """Return repaired floor metadata; never writes or changes the source map.

    The first floor is the measured reference and is preserved exactly. Callers
    must rebuild the graph into a NEW map archive before selecting this result.
    """
    floors = json.loads(json.dumps(saved_map.floors))
    if len(floors) < 2:
        raise ValueError('Map has no upper floor to repair')
    reference = floors[0]
    clearance = float(reference['body_z']-reference['z'])
    if abs(clearance-float(reference['body_height'])) > 1e-6 or np.count_nonzero(saved_map.node_floor == 0) < 20:
        raise ValueError('First-floor reference is inconsistent or lacks supported navigation cells')
    selected = {floor['id'] for floor in floors[1:]} if floor_ids is None else set(floor_ids)
    if not selected or not selected <= {floor['id'] for floor in floors[1:]}:
        raise ValueError('Only existing upper floors may be repaired; first floor stays unchanged')
    for index, floor in enumerate(floors):
        if floor['id'] in selected:
            updated = _floor_from_reference(saved_map.cloud, saved_map.trajectory, float(floor['body_z']),
                clearance, floor['id'], floor.get('label', floor['id']), max_body_height_change)
            floors[index] = dict(floor, **updated)
    return floors


def _clear_connector(cloud, cloud_tree, xy_tree, first, last, body_height,
                     require_footprint=False, radius=.22):
    length = float(np.linalg.norm(last-first))
    if length < 1e-6:
        return True
    probes = first + np.linspace(0., 1., max(2, int(math.ceil(length/.06))+1))[:, None] * (last-first)
    if np.min(cloud_tree.query(probes, workers=1)[0]) <= .14:
        return False
    feet = np.array([[0., 0.], [radius, 0], [-radius, 0], [0, radius], [0, -radius],
                     [radius*.707, radius*.707], [radius*.707, -radius*.707],
                     [-radius*.707, radius*.707], [-radius*.707, -radius*.707]])
    for p in probes:
        ids = xy_tree.query_ball_point(p[:2], .50 if require_footprint else .30)
        nearby = cloud[ids, :3]
        tolerance = .12 if require_footprint else .22
        ground = nearby[np.abs(nearby[:, 2] - (p[2]-body_height)) <= tolerance]
        if len(ground) < 3:
            return False
        if require_footprint and np.max(cKDTree(ground[:, :2]).query(p[:2]+feet, workers=1)[0]) > .13:
            return False
    return True


def build_graph(cloud, trajectory, floors, radius=.22, obstacle_inflation_m=.02):
    """Build supported floor cells plus source-order stair/landing connectors."""
    if not .15 <= radius <= .40 or not 0. <= obstacle_inflation_m <= .10:
        raise ValueError('Physical footprint and obstacle margin are invalid')
    arrays, node_floors, edges = [], [], []
    offset = 0
    for f, floor in enumerate(floors):
        nodes, cells = _floor_nodes(cloud, floor, radius, obstacle_inflation_m=obstacle_inflation_m)
        arrays.append(nodes)
        node_floors.extend([f] * len(nodes))
        lookup = {tuple(cell): offset+i for i, cell in enumerate(cells)}
        for i, (x, y) in enumerate(cells):
            for dx, dy in ((1, 0), (0, 1)):
                other = lookup.get((x+dx, y+dy))
                if other is not None and abs(nodes[i, 2] - nodes[other-offset, 2]) <= .08:
                    edges.append((offset+i, other))
        offset += len(nodes)
    floor_nodes = np.vstack(arrays) if arrays else np.empty((0, 3))
    if not len(floor_nodes):
        raise ValueError('No footprint-supported clear floor cells; inspect the map/calibration before navigation')
    floor_tree = cKDTree(floor_nodes)
    cloud_tree = cKDTree(cloud[:, :3])
    xy_tree = cKDTree(cloud[:, :2])
    body_height = float(np.median([f['body_height'] for f in floors]))
    selected = spatial_trajectory(trajectory)
    trace = trajectory[selected]
    trace_ids = []
    last_trace_id, last_pos = None, None
    for position in trace:
        around = xy_tree.query_ball_point(position[:2], .30)
        below = cloud[around, 2] if around else np.empty(0)
        support = np.count_nonzero((below > position[2]-body_height-.22) &
                                   (below < position[2]-body_height+.22)) >= 3
        clearance = cloud_tree.query(position, workers=1)[0] > .14
        if not support or not clearance:
            last_trace_id, last_pos = None, None
            continue
        node_id = offset + len(trace_ids)
        trace_ids.append(position.copy())
        node_floors.append(-1)
        distance, floor_id = floor_tree.query(position, workers=1)
        if distance <= .27 and _clear_connector(cloud, cloud_tree, xy_tree, position,
                                                floor_nodes[floor_id], body_height):
            edges.append((node_id, int(floor_id)))
        if last_trace_id is not None:
            change = position - last_pos
            horizontal = np.linalg.norm(change[:2])
            length = np.linalg.norm(change)
            # Never infer a vertical link from XY overlap or jump across gaps.
            if .025 <= horizontal and length <= .60 and abs(change[2]) <= 1.2 * horizontal + .025:
                if _clear_connector(cloud, cloud_tree, xy_tree, last_pos, position, body_height):
                    edges.append((last_trace_id, node_id))
        last_trace_id, last_pos = node_id, position
    nodes = np.vstack([floor_nodes, np.asarray(trace_ids).reshape(-1, 3)])
    if len(nodes) > MAX_NODES:
        raise ValueError('Survey graph exceeds bounded preparation budget')
    if not edges:
        raise ValueError('No connected traversable edges in saved map')
    return nodes, np.asarray(edges, dtype=np.int32), np.asarray(node_floors, dtype=np.int16)


def map_digest(arrays, floors, collision_policy=None):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    digest.update(json.dumps(floors, sort_keys=True).encode())
    if collision_policy is not None:
        digest.update(json.dumps(collision_policy, sort_keys=True).encode())
    return digest.hexdigest()


def write_map(destination, cloud, trajectory, quaternions, floors, nodes, edges, node_floor, metadata):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Map name already exists; choose a new name (existing maps are never overwritten)')
    packed = [np.asarray(v) for v in (cloud, trajectory, quaternions, nodes, edges, node_floor)]
    snap_limit = float(metadata.get('max_goal_snap_m', .35))
    if not math.isfinite(snap_limit) or not .15 <= snap_limit <= .50:
        raise ValueError('Goal click snap limit must be 0.15..0.50 m')
    policy = {'footprint_radius_m': float(metadata.get('footprint_radius_m', .22)),
              'obstacle_inflation_m': float(metadata.get('obstacle_inflation_m', .02))}
    if not .15 <= policy['footprint_radius_m'] <= .40 or not 0. <= policy['obstacle_inflation_m'] <= .10:
        raise ValueError('Physical footprint and obstacle margin are invalid')
    start_pose = metadata.get('start_body_pose',
        {'position': trajectory[0].tolist(), 'orientation': quaternions[0].tolist()})
    if (not np.allclose(start_pose['position'], trajectory[0], atol=1e-6, rtol=0.) or
            not np.allclose(start_pose['orientation'], quaternions[0], atol=1e-6, rtol=0.)):
        raise ValueError('Saved start pose does not match the surveyed trajectory')
    result = dict(metadata, schema=MAP_SCHEMA, frame=FRAME, identity_version=2,
                  map_id=map_digest(packed, floors, policy), floors=floors,
                  body_height=float(np.median([f['body_height'] for f in floors])),
                  resolution=GRID_RESOLUTION, **policy,
                  max_goal_snap_m=snap_limit, graph='observed floor support plus saved surveyed 3D stair trajectory',
                  start_body_pose=start_pose)
    destination.mkdir(parents=True)
    np.savez_compressed(destination / 'map.npz', cloud=packed[0], trajectory=packed[1],
                        trajectory_quaternions=packed[2], nodes=packed[3], edges=packed[4], node_floor=packed[5])
    (destination / 'metadata.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return result


class PatrolMap:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / 'metadata.json').read_text())
        if self.metadata.get('schema') != MAP_SCHEMA or self.metadata.get('frame') != FRAME:
            raise ValueError('Unsupported prepared patrol map')
        self.map_id = self.metadata['map_id']
        self.floors = self.metadata['floors']
        self.body_height = float(self.metadata['body_height'])
        self.footprint_radius_m = float(self.metadata.get('footprint_radius_m', .22))
        self.obstacle_inflation_m = float(self.metadata.get('obstacle_inflation_m', 0.))
        if not .15 <= self.footprint_radius_m <= .40 or not 0. <= self.obstacle_inflation_m <= .10:
            raise ValueError('Physical footprint and obstacle margin are invalid')
        self.max_goal_snap_m = float(self.metadata.get('max_goal_snap_m', .35))
        if not math.isfinite(self.max_goal_snap_m) or not .15 <= self.max_goal_snap_m <= .50:
            raise ValueError('Goal click snap limit must be 0.15..0.50 m')
        with np.load(self.directory / 'map.npz', allow_pickle=False) as data:
            self.cloud = data['cloud'].copy()
            self.trajectory = data['trajectory'].copy()
            self.trajectory_quaternions = data['trajectory_quaternions'].copy()
            self.nodes, self.edges, self.node_floor = data['nodes'].copy(), data['edges'].copy(), data['node_floor'].copy()
        for array, columns in ((self.cloud, 4), (self.trajectory, 3), (self.trajectory_quaternions, 4), (self.nodes, 3), (self.edges, 2)):
            if array.ndim != 2 or array.shape[1] != columns or not len(array) or not np.isfinite(array).all():
                raise ValueError('Prepared map contains invalid arrays')
        if (self.edges.dtype.kind not in 'iu' or self.edges.min() < 0 or self.edges.max() >= len(self.nodes)
                or self.node_floor.shape != (len(self.nodes),) or len(self.nodes) > MAX_NODES):
            raise ValueError('Prepared map graph indices are invalid')
        identity_version = self.metadata.get('identity_version', 1)
        if identity_version not in (1, 2):
            raise ValueError('Unsupported prepared map identity version')
        policy = ({'footprint_radius_m': self.footprint_radius_m, 'obstacle_inflation_m': self.obstacle_inflation_m}
                  if identity_version == 2 else None)
        if map_digest([self.cloud, self.trajectory, self.trajectory_quaternions, self.nodes,
                       self.edges, self.node_floor], self.floors, policy) != self.map_id:
            raise ValueError('Prepared map integrity mismatch; re-prepare the original run under a new name')
        self._tree = cKDTree(self.nodes)
        self._cloud_tree = cKDTree(self.cloud[:, :3])
        self._cloud_xy_tree = cKDTree(self.cloud[:, :2])
        self._adjacency = [[] for _ in self.nodes]
        for a, b in self.edges:
            distance = float(np.linalg.norm(self.nodes[a] - self.nodes[b]))
            if not 0 <= distance <= .61 or a == b:
                raise ValueError('Prepared map contains a long/zero navigation edge')
            self._adjacency[a].append((int(b), distance))
            self._adjacency[b].append((int(a), distance))
        self._component = np.full(len(self.nodes), -1, dtype=int)
        self._component_sizes = []
        for initial in range(len(self.nodes)):
            if self._component[initial] >= 0:
                continue
            number = len(self._component_sizes)
            pending, count = [initial], 0
            self._component[initial] = number
            while pending:
                current = pending.pop()
                count += 1
                for nxt, _ in self._adjacency[current]:
                    if self._component[nxt] < 0:
                        self._component[nxt] = number
                        pending.append(nxt)
            self._component_sizes.append(count)

    def floor(self, floor_id):
        matches = [floor for floor in self.floors if floor['id'] == floor_id]
        if len(matches) != 1:
            raise ValueError('Unknown floor; select a floor from this saved map')
        return matches[0]

    def snap_goal(self, floor_id, x, y):
        floor = self.floor(floor_id)
        if not np.isfinite([x, y]).all():
            raise ValueError('Goal coordinates must be finite')
        index = self.floors.index(floor)
        ids = np.flatnonzero(self.node_floor == index)
        if not len(ids):
            raise ValueError('Selected floor has no supported navigation cells\n'
                             f"{floor.get('label', floor_id)}：可选地面单元为 0，当前楼层不能添加导航目标。")
        distances = np.linalg.norm(self.nodes[ids, :2] - [x, y], axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > self.max_goal_snap_m:
            safe = self.nodes[ids[nearest]]
            raise ValueError('Target is outside observed, footprint-supported free floor; choose a visible free cell\n'
                             f"{floor.get('label', floor_id)}：点击 ({x:.2f}, {y:.2f})；最近可选位置 "
                             f"({safe[0]:.2f}, {safe[1]:.2f})，距离 {distances[nearest]:.2f} 米，超过 {self.max_goal_snap_m:.2f} 米范围。")
        return self.nodes[ids[nearest]].copy()

    def _nearest(self, xyz, role='机器狗或目标'):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError('Expected finite body XYZ goal')
        distance, node = self._tree.query(xyz, workers=1)
        if distance > .40:
            raise ValueError('Robot/goal is outside the prepared traversable graph\n'
                f'{role} XYZ={np.round(xyz, 3).tolist()}；最近通路 XYZ={np.round(self.nodes[node], 3).tolist()}，距离 {distance:.3f} 米。')
        if distance > 1e-6:
            floor_index = int(self.node_floor[node])
            if floor_index < 0 and distance > .08:
                raise ValueError('Robot is too far from the surveyed stair centreline')
            height = self.floors[floor_index]['body_height'] if floor_index >= 0 else self.body_height
            if not _clear_connector(self.cloud, self._cloud_tree, self._cloud_xy_tree,
                                    xyz, self.nodes[node], height, require_footprint=floor_index >= 0):
                raise ValueError('Connection to route crosses an obstacle or unobserved floor support')
        return int(node)

    def _survey_body_clear(self, path, floor):
        """Check the body cylinder, with an independent extra obstacle margin.

        The floor itself is excluded by observed ground height, not by shrinking
        the robot's horizontal radius. This is only for a recorded start prefix.
        """
        radius = self.footprint_radius_m+self.obstacle_inflation_m
        for first, last in zip(path, path[1:]):
            length = float(np.linalg.norm(last-first))
            if length > .351:
                return False
            samples = first + np.linspace(0., 1., max(2, int(math.ceil(length/.04))+1))[:, None]*(last-first)
            for p in samples:
                ids = self._cloud_xy_tree.query_ball_point(p[:2], radius)
                heights = self.cloud[ids, 2]
                if np.any((heights > floor['z']+.14) & (heights < p[2]+.27)):
                    return False
        return True

    def _survey_start_attachment(self, xyz, end=None):
        """Follow a bounded, ordered *actually surveyed* startup prefix.

        The original first metres can lack ground returns in the LiDAR blind
        area. Their recorded motion remains evidence of that narrow corridor;
        no other unknown grid cell becomes traversable and no direct shortcut
        to the nearest visible green cell is allowed.
        """
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError('Invalid robot start XYZ')
        raw = self.trajectory[spatial_trajectory(self.trajectory, .04)]
        prefix = [raw[0]]
        arc = 0.
        for p in raw[1:]:
            step = float(np.linalg.norm(p-prefix[-1]))
            if step > .35 or arc+step > 2. or abs(p[2]-raw[0, 2]) > .20:
                break
            if step > 1e-6:
                prefix.append(p)
                arc += step
        if len(prefix) < 2:
            raise ValueError('保存轨迹的起始连续段不足，不能连接当前起点')
        prefix = np.asarray(prefix)
        a, delta = prefix[:-1], np.diff(prefix, axis=0)
        ratio = np.clip(np.sum((xyz-a)*delta, axis=1)/np.sum(delta*delta, axis=1), 0., 1.)
        projected = a+ratio[:, None]*delta
        gaps = np.linalg.norm(projected-xyz, axis=1)
        segment = int(np.argmin(gaps))
        if gaps[segment] > .15:
            raise ValueError(f'当前起点距已走过的建图起始轨迹 {gaps[segment]:.3f} 米，不能跨未知区域连接')
        floor = min(self.floors, key=lambda f: abs(float(f['body_z'])-float(xyz[2])))
        if abs(float(floor['body_z'])-float(xyz[2])) > .25:
            raise ValueError('当前起点高度不在已走过的起始楼层')
        path = [xyz.copy(), projected[segment].copy()]
        component = None if end is None else self._component[end]
        for p in prefix[segment+1:]:
            if np.linalg.norm(p-path[-1]) > 1e-6:
                path.append(p.copy())
            if not self._survey_body_clear(np.asarray(path[-2:]), floor):
                raise ValueError('保存的起始通路被地图中的障碍占据，不能绕过机身净空检查')
            ids = self._tree.query_ball_point(p, .15)
            ids.sort(key=lambda n: float(np.linalg.norm(self.nodes[n]-p)))
            for node in ids:
                if self._component_sizes[self._component[node]] < 2 or (component is not None and self._component[node] != component):
                    continue
                if not self._survey_body_clear(np.asarray([p, self.nodes[node]]), floor):
                    continue
                if not self._survey_body_clear(np.asarray(path[:2]), floor):
                    raise ValueError('当前位置到已走过起始轨迹之间存在障碍')
                joined = np.asarray([*path, self.nodes[node].copy()])
                return int(node), joined
        raise ValueError('已走过的两米起始轨迹内，没有连接目标所在通路的入口；没有扩大未知区域')

    def start_attachment_report(self):
        start = np.asarray(self.metadata['start_body_pose']['position'], dtype=float)
        distance, nearest = self._tree.query(start, workers=1)
        try:
            try:
                node = self._nearest(start, '保存的起点')
                if self._component_sizes[self._component[node]] < 2:
                    raise ValueError('Saved start graph node is isolated')
                reason = '保存起点已在可用通路上'
            except ValueError:
                node, _ = self._survey_start_attachment(start)
                reason = '沿实际走过的有序起始轨迹接入通路，未填充未知地面'
            return {'attached': True, 'reason': reason, 'node': int(node),
                    'distance_m': float(distance), 'candidate_nodes': [int(node)]}
        except ValueError as exc:
            return {'attached': False, 'reason': str(exc), 'node': None,
                    'distance_m': float(distance), 'candidate_nodes': []}

    def _search(self, start, end):
        queue, costs, previous = [(0., start)], {start: 0.}, {}
        while queue:
            cost, current = heapq.heappop(queue)
            if cost != costs[current]:
                continue
            if current == end:
                path = [end]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                return path[::-1]
            for nxt, distance in self._adjacency[current]:
                candidate = cost + distance
                if candidate < costs.get(nxt, math.inf):
                    costs[nxt], previous[nxt] = candidate, current
                    heapq.heappush(queue, (candidate, nxt))
        raise ValueError('No observed connected route to target; no vertical shortcut between floors is allowed')

    def plan(self, start_xyz, goals):
        current = np.asarray(start_xyz, dtype=float)
        if len(goals) == 0:
            raise ValueError('Add at least one goal')
        route = [current.copy()]
        for goal in goals:
            if isinstance(goal, dict):
                goal = self.snap_goal(goal['floor_id'], goal['x'], goal['y'])
            goal = np.asarray(goal, dtype=float)
            end = self._nearest(goal, '目标点')
            prefix = []
            try:
                start = self._nearest(current, '机器狗当前起点')
                if self._component[start] != self._component[end]:
                    raise ValueError('No observed connected route: 当前最近通路与目标不连通')
            except ValueError as direct_error:
                try:
                    start, startup_path = self._survey_start_attachment(current, end)
                    prefix = list(startup_path[1:])
                except ValueError as attachment_error:
                    raise ValueError(f'{direct_error}\n起始实测轨迹接入失败：{attachment_error}') from attachment_error
            ids = self._search(start, end)
            for p in [*prefix, *self.nodes[ids], goal]:
                distance = np.linalg.norm(p - route[-1])
                if distance < .025:
                    continue
                if distance > .61:
                    raise ValueError('Unverified route connector is too long')
                count = int(math.ceil(distance / .20))
                first = route[-1].copy()
                route.extend(first + (p-first) * (j/count) for j in range(1, count+1))
            current = goal
        if len(route) < 2:
            raise ValueError('Target is already at current body position')
        return np.asarray(route)

    def floor_cloud(self, floor_id):
        floor = self.floor(floor_id)
        higher = [f['z'] for f in self.floors if f['z'] > floor['z']+.1]
        upper = min(floor['z']+1.5, min(higher)-.15 if higher else math.inf)
        return self.cloud[(self.cloud[:, 2] >= floor['z']-.10) & (self.cloud[:, 2] <= upper)].copy()

    def floor_grid(self, floor_id):
        floor = self.floor(floor_id)
        index = self.floors.index(floor)
        points = self.nodes[self.node_floor == index]
        if not len(points):
            raise ValueError('Selected floor has no walkable cells')
        cells = np.floor(points[:, :2] / GRID_RESOLUTION).astype(int)
        low, high = cells.min(axis=0)-1, cells.max(axis=0)+1
        width, height = (high-low+1).tolist()
        if width * height > 2000000:
            raise ValueError('Floor view exceeds display budget')
        data = np.full((height, width), -1, dtype=np.int8)
        offset = cells-low
        data[offset[:, 1], offset[:, 0]] = 0
        return {'origin': (low * GRID_RESOLUTION).tolist(), 'resolution': GRID_RESOLUTION,
                'width': width, 'height': height, 'data': data}
