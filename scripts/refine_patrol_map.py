#!/usr/bin/env python3
"""Rebuild a cached patrol graph with an explicit extra obstacle margin.

The surveyed cloud, trajectory, floors and calibration are copied unchanged to
a new map. This offline operation never scans source PCDs, migrates a queue,
contacts ROS, or starts movement.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from louti_bringup import patrol_map
from repair_patrol_map import NAME, _counts, _project_path


def refine(source, name, root=ROOT, obstacle_inflation_m=.02):
    root = Path(root).expanduser().resolve(strict=True)
    if not NAME.fullmatch(name or ''):
        raise ValueError('地图名只能包含 1–64 位字母、数字、下划线和短横线')
    if (isinstance(obstacle_inflation_m, bool)
            or not isinstance(obstacle_inflation_m, (float, int))
            or not math.isfinite(obstacle_inflation_m)
            or not 0 <= obstacle_inflation_m <= .10):
        raise ValueError('额外障碍膨胀必须是 0–0.10 米的有限数值')
    maps_dir = _project_path(root/'runtime/patrol/maps', root, exists=True)
    source = _project_path(source, root, exists=True)
    if source.parent != maps_dir or not source.is_dir():
        raise ValueError('源地图必须是本项目 runtime/patrol/maps 下的已准备地图')
    for filename in ('metadata.json', 'map.npz'):
        _project_path(source/filename, root, exists=True)
    destination = _project_path(maps_dir/name, root)
    if destination.exists():
        raise ValueError('新地图名称已存在；不会覆盖原地图或已有地图')
    lock_path = _project_path(root/'runtime/patrol/refine.lock', root)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('另一个地图精化正在运行，请等待其完成') from exc
        return _refine_locked(source, destination, root, float(obstacle_inflation_m))


def _refine_locked(source, destination, root, margin):
    print('正在读取缓存地图；保留楼层、原始点云、轨迹和传感器标定，不重新扫描 PCD。', flush=True)
    original = patrol_map.PatrolMap(source)
    radius = float(original.metadata.get('footprint_radius_m', .22))
    if not math.isfinite(radius) or not .15 <= radius <= .40:
        raise ValueError('保存地图的机器狗物理足迹半径无效')
    print(f'机器狗物理足迹半径 {radius:.3f} 米；额外障碍膨胀 {margin:.3f} 米；'
          f'总障碍净空半径 {radius+margin:.3f} 米。', flush=True)
    floors = deepcopy(original.floors)
    nodes, edges, node_floor = patrol_map.build_graph(original.cloud, original.trajectory, floors,
        radius=radius, obstacle_inflation_m=margin)
    before, after = _counts(original.node_floor, original.floors), _counts(node_floor, floors)
    metadata = deepcopy(original.metadata)
    metadata.update(name=destination.name, footprint_radius_m=radius, obstacle_inflation_m=margin)
    history = list(metadata.get('refine_history', []))
    history.append({'source_map_id': original.map_id, 'source_map': str(source.relative_to(root)),
        'method': 'cached cloud; unchanged floors and survey; physical footprint plus obstacle margin',
        'footprint_radius_m': radius, 'obstacle_inflation_m': margin,
        'previous_floor_cells': before, 'refined_floor_cells': after,
        'queues_migrated': False})
    metadata['refine_history'] = history
    created_destination = False
    with tempfile.TemporaryDirectory(prefix='.refine-', dir=destination.parent) as temporary:
        candidate_path = Path(temporary)/'candidate'
        patrol_map.write_map(candidate_path, original.cloud, original.trajectory,
            original.trajectory_quaternions, floors, nodes, edges, node_floor, metadata)
        candidate = patrol_map.PatrolMap(candidate_path)
        for key in ('calibration', 'start_body_pose'):
            if candidate.metadata.get(key) != original.metadata.get(key):
                raise ValueError(f'精化不能改变原始 {key}；未保存新地图')
        if candidate.map_id == original.map_id:
            raise ValueError('精化未产生独立地图标识；为避免混用旧点位，未保存新地图')
        attachment = candidate.start_attachment_report()
        print('保存起点连接检查：'+json.dumps(attachment, ensure_ascii=False, allow_nan=False), flush=True)
        reachable = set(int(node) for node in attachment['candidate_nodes'])
        pending = list(reachable)
        while pending:
            for node, _ in candidate._adjacency[pending.pop()]:
                if node not in reachable:
                    reachable.add(node)
                    pending.append(node)
        connected = {floor['id']: int(sum(candidate.node_floor[node] == index for node in reachable))
                     for index, floor in enumerate(floors)}
        print('保存起点可达地面单元：'+json.dumps(connected, ensure_ascii=False), flush=True)
        if not attachment['attached']:
            print('当前保存起点尚不能连接到导航图；新地图会保存，但此问题解决前不能从该起点启动路线。', flush=True)
        try:
            # Reserve without replacing a concurrently created map. Install
            # metadata last so an incomplete directory cannot be loaded.
            destination.mkdir()
            created_destination = True
            (candidate_path/'map.npz').replace(destination/'map.npz')
            (candidate_path/'metadata.json').replace(destination/'metadata.json')
        except BaseException:
            if created_destination:
                shutil.rmtree(destination)
            raise
    for floor in floors:
        print(f"{floor.get('label', floor['id'])}：地面 Z {floor['z']:.3f} 米（保持不变）；"
              f"可选地面单元 {before[floor['id']]} → {after[floor['id']]}", flush=True)
    print(f'新地图：{destination}\n新地图 ID：{candidate.map_id}\n'
          '原地图和原点位未改动；请在新地图重新选择目标。尚未加载地图或启用运动。', flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--obstacle-inflation-m', type=float, default=.02)
    args = parser.parse_args()
    try:
        refine(args.source, args.name, args.root, args.obstacle_inflation_m)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'地图精化未完成：{exc}\n')


if __name__ == '__main__':
    main()
