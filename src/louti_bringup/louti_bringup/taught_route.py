"""Named continuous teaching routes, bound to an unchanged saved map."""
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from .geometry import transform, matrix_quaternion
from .survey_replay import extract_survey_replay


SCHEMA = 'louti-taught-route-v1'


def recording_live_blocker(state, now, ros_now):
    if state['armed'] or now-state['armed_rx'] > .5:
        return '运动门控未确认禁用'
    if not state['live'] or now-state['live_rx'] > .5:
        return '实时机身定位无效或状态过期'
    if state['body'] is None or not -.1 <= ros_now-state['body_stamp'] <= .7 or now-state['body_rx'] > .7:
        return '等待新鲜机身位姿'
    return ''


def recording_blocker(state, map_id, now, ros_now):
    live = recording_live_blocker(state, now, ros_now)
    if live:
        return live
    row = state['status']
    if (not row.get('valid') or now-state['status_rx'] > .5
            or row.get('map_id') != map_id or row.get('session_id') != state['session']
            or not row.get('calibration_verified')):
        return '地图定位未就绪：'+str(row.get('reason', '等待地图匹配'))
    if state['alignment'] is None or now-state['alignment_rx'] > .5:
        return '等待地图坐标变换'
    return ''


class TeachingJournal:
    """Append-only evidence on the host bind mount, never a runnable route."""
    def __init__(self, destination, map_id):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.path = destination.with_name(destination.stem+'.'+uuid4().hex[:12]+'.partial.jsonl')
        self.stream = self.path.open('x', encoding='utf-8', buffering=1)
        self.synced = -math.inf
        self.write(kind='header', schema='louti-teaching-journal-v1', complete=False,
                   map_id=map_id, destination=destination.name)

    def write(self, **values):
        self.stream.write(json.dumps(values, ensure_ascii=False, allow_nan=False)+'\n')
        self.stream.flush()
        now = time.monotonic()
        if now-self.synced >= 1.:
            os.fsync(self.stream.fileno())
            self.synced = now

    def close(self):
        if not self.stream.closed:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()


class TeachingCapture:
    """Buffer real world poses during a bounded map-only reconfirmation.

    No interpolation, fabricated timestamps or movement commands. After a fresh
    verified alignment returns, reproject the buffered samples with it and check
    both the alignment correction and the ordinary route continuity constraints.
    """
    def __init__(self, recorder, grace_sec=4.):
        self.recorder = recorder
        self.grace_sec = grace_sec
        self.pending = []
        self.pending_since = None
        self.last_world = None
        self.last_stamp = None
        self.last_alignment = None
        self.warmup = None
        self.recovered_frames = 0

    def step(self, state, now, ros_now):
        r = self.recorder
        live = recording_live_blocker(state, now, ros_now)
        reason = recording_blocker(state, r.map.map_id, now, ros_now)
        if not r.positions:
            if reason:
                self.warmup = None
                return '等待｜'+reason
            if self.warmup is None:
                self.warmup = now
            if now-self.warmup < 1.:
                return '等待｜定位稳定确认中'
        else:
            if state['session'] != r.session:
                r.fail('录制期间实时定位会话改变')
            row = state['status']
            if row.get('map_id') != r.map.map_id or row.get('session_id') != r.session:
                r.fail('录制地图或定位会话改变')
            if not row.get('calibration_verified'):
                r.fail('录制传感器标定不再有效')
            if live:
                r.fail(live+'；原始数据已保留，请用遥控停车')
        if self.pending_since is not None and now-self.pending_since > self.grace_sec:
            r.fail(f'地图重新确认超过 {self.grace_sec:.0f} 秒；暂存数据已保留，未连接未确认段')
        stamp, world = state['body_stamp'], state['body']
        if self.last_stamp is not None:
            if stamp < self.last_stamp or stamp-self.last_stamp > .8:
                r.fail('实时录制源时间中断或倒序')
            if stamp > self.last_stamp and np.linalg.norm(world[:3,3]-self.last_world[:3,3]) > .35:
                r.fail('实时机身定位跳变超过 0.35 米')
        fresh = self.last_stamp is None or stamp > self.last_stamp
        if fresh:
            self.last_stamp, self.last_world = stamp, world.copy()
        if reason:
            if self.pending_since is None:
                self.pending_since = now
            if fresh:
                self.pending.append((world.copy(), stamp, state['session']))
            return f'地图重新确认｜暂存 {len(self.pending)} 帧｜{now-self.pending_since:.1f}/{self.grace_sec:.0f} 秒；'+reason
        alignment = state['alignment']
        rows = self.pending + ([(world.copy(), stamp, state['session'])] if fresh else [])
        if self.pending_since is not None and rows:
            rotation = self.last_alignment[:3,:3].T @ alignment[:3,:3]
            turn = math.acos(float(np.clip((np.trace(rotation)-1.)/2., -1., 1.)))
            # Bound correction where the robot was, not at the map origin.
            probes = [pose for pose, _, _ in rows]
            shift = max(np.linalg.norm((alignment@pose)[:3,3]-(self.last_alignment@pose)[:3,3]) for pose in probes)
            if shift > .20 or turn > math.radians(5.):
                r.fail(f'地图恢复后位置修正 {shift:.3f} 米/转角 {math.degrees(turn):.1f} 度过大；未拼接暂存段')
        for pose, source_stamp, session in rows:
            mapped = alignment @ pose
            r.append(mapped[:3,3], matrix_quaternion(mapped[:3,:3]), source_stamp, session)
        self.recovered_frames += len(self.pending)
        self.pending.clear()
        self.pending_since = None
        self.last_alignment = alignment.copy()
        return f'录制中｜{len(r.positions)} 帧｜累计 {r.length:.1f} 米｜已恢复暂存 {self.recovered_frames} 帧'

    def save(self, destination):
        if self.pending_since is not None:
            raise ValueError('还有暂存帧等待地图确认；请遥控停稳，确认恢复后再输入 q')
        return self.recorder.save(destination)


def replay_from_record(map_object, data):
    if (not isinstance(data, dict) or data.get('schema') != SCHEMA
            or data.get('frame') != 'louti_map' or data.get('map_id') != map_object.map_id
            or data.get('complete') is not True or not data.get('session_id')):
        raise ValueError('新轨迹不完整或不属于这张地图；不会退回旧轨迹')
    points = np.asarray(data.get('positions'), dtype=float)
    quaternions = np.asarray(data.get('orientations'), dtype=float)
    stamps = np.asarray(data.get('source_stamps'), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 200000
            or quaternions.shape != (len(points), 4) or stamps.shape != (len(points),)
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0.)
            or np.any(np.diff(stamps) > .8)):
        raise ValueError('新轨迹的位姿或时间连续性无效，不能跨过录制断点')
    check_start(map_object, points[0], quaternions[0])
    view = SimpleNamespace(trajectory=points, trajectory_quaternions=quaternions,
        metadata={'start_body_pose': {'position': points[0].tolist()}})
    return extract_survey_replay(view)


def load_replay_route(map_object, path=None):
    if not path:
        return extract_survey_replay(map_object)
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000_000:
        raise ValueError('新轨迹文件不存在或无效；不会使用旧轨迹')
    return replay_from_record(map_object, json.loads(path.read_text()))


def check_start(map_object, position, orientation):
    saved = map_object.metadata['start_body_pose']
    original = transform(saved['position'], saved['orientation'])
    actual = transform(position, orientation)
    rotation = original[:3, :3].T @ actual[:3, :3]
    error = math.acos(float(np.clip((np.trace(rotation)-1.)/2., -1., 1.)))
    if np.linalg.norm(actual[:3, 3]-original[:3, 3]) > .30 or error > .5:
        raise ValueError('请先放回原地图起点并保持原朝向，再录制新轨迹')


class TeachingRoute:
    """Accept only a contiguous, verified sequence; faults cannot be saved."""
    def __init__(self, map_object, journal=None):
        self.map = map_object
        self.journal = journal
        self.session = None
        self.positions, self.orientations, self.stamps = [], [], []
        self.length = 0.
        self.fault = None

    def fail(self, reason):
        self.fault = self.fault or str(reason)
        raise ValueError(self.fault)

    def append(self, position, orientation, stamp, session):
        if self.fault:
            raise ValueError(self.fault)
        try:
            pose = transform(position, orientation)
            if not session or not math.isfinite(stamp) or stamp <= 0.:
                raise ValueError('缺少有效会话或源时间')
            if not self.positions:
                check_start(self.map, position, orientation)
            else:
                if session != self.session:
                    raise ValueError('录制期间里程计会话改变，不能拼接轨迹')
                dt = stamp-self.stamps[-1]
                if not 0. < dt <= .8:
                    raise ValueError('录制源时间中断或倒序，不能补线跨过断点')
                distance = float(np.linalg.norm(pose[:3, 3]-self.positions[-1]))
                if distance > .35:
                    raise ValueError('录制位姿跳变超过 0.35 米，不能连接为路线')
                self.length += distance
            if len(self.positions) >= 200000:
                raise ValueError('录制超过最大采样数，请分次录制')
        except (TypeError, ValueError) as exc:
            self.fail(exc)
        self.session = session
        self.positions.append(pose[:3, 3].tolist())
        self.orientations.append(list(map(float, orientation)))
        self.stamps.append(float(stamp))
        if self.journal is not None:
            self.journal.write(kind='accepted', position=self.positions[-1],
                orientation=self.orientations[-1], source_stamp=float(stamp), session_id=session)

    def save(self, path):
        if self.fault:
            raise ValueError(self.fault)
        data = dict(schema=SCHEMA, frame='louti_map', map_id=self.map.map_id,
            session_id=self.session, complete=True, positions=self.positions,
            orientations=self.orientations, source_stamps=self.stamps)
        replay = replay_from_record(self.map, data)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish the complete file atomically and exclusively. A partial write
        # cannot masquerade as a finished route or overwrite an earlier one.
        temporary = path.with_name('.'+path.name+'.'+uuid4().hex+'.pending')
        try:
            with temporary.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return replay
