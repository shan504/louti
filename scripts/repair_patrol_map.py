#!/usr/bin/env python3
"""Repair cached upper-floor support and preserve validated goals in a new map.

This is an offline operation: no source PCD rescan, ROS, Docker, robot command,
old-map overwrite, or automatic mission start is performed.
"""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup import patrol_map
from louti_bringup.patrol_mission_core import Mission


NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')


def _project_path(path, root, *, exists=False):
    """Reject external paths and symlinks before following a cached map/queue."""
    path = Path(path).expanduser().absolute()
    if path != root and root not in path.parents:
        raise ValueError('修复输入和输出必须位于当前室内项目内')
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError('地图和点位路径不能经过符号链接')
        current = current.parent
    path = path.resolve(strict=exists)
    if path != root and root not in path.parents:
        raise ValueError('地图和点位路径不能离开当前室内项目')
    return path


def _counts(node_floor, floors):
    return {floor['id']: int(np.count_nonzero(node_floor == index))
            for index, floor in enumerate(floors)}


def repair(source, name, root=ROOT, queue_name='last_session'):
    root = Path(root).expanduser().resolve(strict=True)
    if not NAME.fullmatch(name or '') or not NAME.fullmatch(queue_name or ''):
        raise ValueError('地图名和队列名只能包含 1–64 位字母、数字、下划线和短横线')
    maps_dir = _project_path(root/'runtime/patrol/maps', root, exists=True)
    source = _project_path(source, root, exists=True)
    if source.parent != maps_dir or not source.is_dir():
        raise ValueError('源地图必须是本项目 runtime/patrol/maps 下的已准备地图')
    destination = _project_path(maps_dir/name, root)
    if destination.exists():
        raise ValueError('新地图名称已存在；原地图不会被覆盖，请换一个名称')
    # The lock only serializes this offline repair, never motor ownership.
    lock_path = _project_path(root/'runtime/patrol/repair.lock', root)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('另一个地图修复正在运行，请等待其完成') from exc
        return _repair_locked(source, destination, root, queue_name)


def _repair_locked(source, destination, root, queue_name):
    print('正在读取已缓存地图和已保存点位；不会重新扫描原始 PCD…', flush=True)
    original = patrol_map.PatrolMap(source)
    if len(original.floors) < 2:
        raise ValueError('当前缓存地图没有第二个楼层，不能执行上层地面修复')
    queue_directory = _project_path(root/'runtime/patrol/queues'/original.map_id, root, exists=True)
    queue_path = _project_path(queue_directory/(queue_name+'.json'), root, exists=True)
    original_queue_bytes = queue_path.read_bytes()
    recovered = Mission(original.map_id)
    recovered.load(queue_directory, queue_name)
    floors = patrol_map.repair_floor_levels(original)
    if len(floors) != len(original.floors) or floors[0] != original.floors[0]:
        raise ValueError('修复必须完整保留一楼参数，且不能更改楼层数量')
    if [f['id'] for f in floors] != [f['id'] for f in original.floors]:
        raise ValueError('修复不能更改楼层标识或顺序')
    changed = [index for index in range(1, len(floors)) if floors[index] != original.floors[index]]
    if not changed:
        raise ValueError('没有找到需要修正且有实测支持的上层地面；未创建新地图')
    print('正在重新计算现有点云的支撑地面和三维通道，保留原足迹/净空检查…', flush=True)
    nodes, edges, node_floor = patrol_map.build_graph(original.cloud, original.trajectory, floors)
    before, after = _counts(original.node_floor, original.floors), _counts(node_floor, floors)
    for index in changed:
        floor_id = floors[index]['id']
        if after[floor_id] <= 0 or after[floor_id] <= before[floor_id]:
            raise ValueError(f'{floor_id} 修复后地面覆盖没有改善（{before[floor_id]} → {after[floor_id]}），未保存')
    for index in range(1, len(floors)):
        if after[floors[index]['id']] == 0:
            raise ValueError('修复后的上层仍没有支撑地面单元，未保存')
    metadata = deepcopy(original.metadata)
    metadata.update(name=destination.name, max_goal_snap_m=.50)
    history = list(metadata.get('repair_history', []))
    history.append({'source_map_id': original.map_id, 'source_map': str(source.relative_to(root)),
        'method': 'cached cloud, consistent body-height floor evidence, unchanged traversability checks',
        'preserved_floor_ids': [floors[0]['id']],
        'repaired_floor_ids': [floors[index]['id'] for index in changed],
        'previous_floors': deepcopy(original.floors), 'previous_floor_cells': before,
        'repaired_floor_cells': after, 'source_queue': queue_name,
        'source_queue_completed': recovered.index})
    metadata['repair_history'] = history
    created_destination = False
    created_queue = False
    output_queue = None
    with tempfile.TemporaryDirectory(prefix='.repair-', dir=destination.parent) as temporary:
        temporary = Path(temporary)
        candidate_path = temporary/'candidate'
        result = patrol_map.write_map(candidate_path, original.cloud, original.trajectory,
            original.trajectory_quaternions, floors, nodes, edges, node_floor, metadata)
        candidate = patrol_map.PatrolMap(candidate_path)
        if candidate.map_id == original.map_id:
            raise ValueError('修复没有产生新的地图标识，未保存')
        # Preserve exact accepted XYZ and yaw. Never silently shift a user's
        # goal onto a different floor or rewrite it to a distant free cell.
        for number, goal in enumerate(recovered.goals, 1):
            snapped = candidate.snap_goal(goal.floor_id, *goal.position[:2])
            difference = float(np.linalg.norm(np.asarray(snapped)-goal.position))
            if not np.isfinite(difference) or difference > .04:
                raise ValueError(f'第 {number} 个原点位与修复地图不一致（偏差 {difference:.3f} 米），原队列未改动')
        recovered.map_id = candidate.map_id
        recovered.phase = 'paused'
        recovered.reason = '点位已从原地图验证恢复；完成定位后明确点击开始或继续'
        recovered.session = None
        recovered.path = recovered.alignment = None
        staged_queue = recovered.save(temporary/'queues', 'recovered')
        queue_target_dir = _project_path(root/'runtime/patrol/queues'/candidate.map_id, root)
        output_queue = _project_path(queue_target_dir/'recovered.json', root)
        if output_queue.exists():
            raise ValueError('修复地图的 recovered 队列已存在；不会覆盖已有点位')
        if queue_path.read_bytes() != original_queue_bytes:
            raise ValueError('原点位队列在修复过程中发生变化，请暂停编辑后重试')
        try:
            # mkdir and open('x') reserve new outputs without ever replacing an
            # existing map or queue, including an output created concurrently.
            destination.mkdir()
            created_destination = True
            queue_target_dir.mkdir(parents=True, exist_ok=True)
            with output_queue.open('x', encoding='utf-8') as stream:
                created_queue = True
                stream.write(staged_queue.read_text())
            (candidate_path/'map.npz').replace(destination/'map.npz')
            # Metadata is installed last, so incomplete output is not loadable.
            (candidate_path/'metadata.json').replace(destination/'metadata.json')
        except BaseException:
            if created_queue:
                output_queue.unlink(missing_ok=True)
            if created_destination:
                shutil.rmtree(destination)
            raise
    for index, floor in enumerate(floors):
        old = original.floors[index]
        print(f"{floor['label']}：地面 Z {old['z']:.3f} → {floor['z']:.3f}；"
              f"可选地面单元 {before[floor['id']]} → {after[floor['id']]}", flush=True)
    print(f'新地图：{destination}\n新地图 ID：{result["map_id"]}\n'
          f'已恢复 {len(recovered.goals)} 个点位，保留已完成数量 {recovered.index}；队列名称：recovered\n'
          f'队列文件：{output_queue}\n原地图和原队列未改动；尚未加载点位或启用运动。', flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--queue-name', default='last_session')
    args = parser.parse_args()
    try:
        repair(args.source, args.name, args.root, args.queue_name)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'地图修复未完成：{exc}\n')


if __name__ == '__main__':
    main()
