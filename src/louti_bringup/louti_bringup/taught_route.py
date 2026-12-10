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
PREPARED_SCHEMA = 'louti-taught-route-v2'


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
    """Record continuous LIO in one initially verified map frame.

    A teaching run is human-driven data capture. Ongoing scan/map registration
    is diagnostic, not a deadline for capturing fresh, continuous odometry.
    Keeping one anchor also prevents per-scan ICP corrections from deforming
    the recorded geometry. This is not a claim of drift-free localization.
    """
    def __init__(self, recorder, *, resilient=False):
        self.recorder = recorder
        self.resilient = resilient
        self.anchor = None
        self.last_stamp = None
        self.warmup = None
        self.map_warning = ''
        self.audit = None
        self.waiting_live = False

    def step(self, state, now, ros_now):
        try:
            return self._step(state, now, ros_now)
        except ValueError as exc:
            if not self.resilient:
                raise
            # A broken coordinate epoch must not be silently joined. Keep the
            # process/journal alive so the operator retains all evidence.
            self.recorder.fault = self.recorder.fault or str(exc)
            return '录制连接待处理｜'+str(exc)+'；采集记录持续保留，请遥控停稳；不能跨断点生成完整路线'

    def _step(self, state, now, ros_now):
        r = self.recorder
        if r.fault:
            raise ValueError(r.fault)
        live = recording_live_blocker(state, now, ros_now)
        reason = recording_blocker(state, r.map.map_id, now, ros_now)
        if self.anchor is None:
            if reason:
                self.warmup = None
                return '等待｜'+reason
            if self.warmup is None:
                self.warmup = now
            if now-self.warmup < 1.:
                return '等待｜定位稳定确认中'
            from .patrol_localization import checked_transform
            self.anchor = checked_transform(state['alignment'])
            self.audit = dict(mode='initial_map_anchor', anchor_verified=True,
                map_from_world=self.anchor.tolist(), anchor_source_stamp=float(state['body_stamp']),
                map_confirmed_samples=0, map_unconfirmed_samples=0,
                max_confirmed_correction_m=0., max_confirmed_correction_deg=0.,
                last_map_warning=None)
            r.provenance = self.audit
            if r.journal is not None:
                r.journal.write(kind='anchor', session_id=state['session'], map_id=r.map.map_id,
                    map_from_world=self.anchor.tolist(), source_stamp=float(state['body_stamp']),
                    map_status=state['status'])
        else:
            if state['session'] != r.session:
                r.fail('录制期间实时定位会话改变')
            row = state['status']
            # A dead audit worker does not invalidate the already checked anchor.
            # An explicit, fresh identity/calibration contradiction still does.
            if now-state['status_rx'] <= .5:
                if row.get('map_id') != r.map.map_id or row.get('session_id') != r.session:
                    r.fail('录制地图或定位会话改变')
                if not row.get('calibration_verified'):
                    r.fail('录制传感器标定不再有效')
            if live:
                if self.resilient:
                    self.waiting_live = True
                    return '录制等待恢复｜'+live+'；请遥控停稳，恢复后自动检查连续性；已有记录保留'
                r.fail(live+'；原始数据已保留，请用遥控停车')
        self.waiting_live = False
        stamp, world = state['body_stamp'], state['body']
        if self.last_stamp is not None and stamp < self.last_stamp:
            r.fail('实时录制源时间倒序')
        fresh = self.last_stamp is None or stamp > self.last_stamp
        self.map_warning = reason
        if fresh:
            mapped = self.anchor @ world
            # append checks time gaps, pose steps, session and original start.
            r.append(mapped[:3,3], matrix_quaternion(mapped[:3,:3]), stamp, state['session'])
            self.last_stamp = stamp
            if reason:
                self.audit['map_unconfirmed_samples'] += 1
                self.audit['last_map_warning'] = reason
            else:
                from .patrol_localization import transform_difference
                shift, turn = transform_difference(self.anchor, state['alignment'], world[:3,3])
                self.audit['map_confirmed_samples'] += 1
                self.audit['max_confirmed_correction_m'] = max(self.audit['max_confirmed_correction_m'], shift)
                self.audit['max_confirmed_correction_deg'] = max(self.audit['max_confirmed_correction_deg'], math.degrees(turn))
        label = f'录制中｜{len(r.positions)} 帧｜累计 {r.length:.1f} 米｜固定起点锚定'
        if reason:
            return label+'｜地图复核未通过，按连续 LIO 记录；'+reason
        return label+'｜地图复核正常'

    def save(self, destination, *, optimize_stairs=False):
        if self.waiting_live:
            raise ValueError('仍在等待有效实时位姿，终点尚未确认；恢复后再输入 q 保存')
        return self.recorder.save(destination, optimize_stairs=optimize_stairs)


def replay_from_record(map_object, data):
    if (not isinstance(data, dict) or data.get('schema') not in (SCHEMA, PREPARED_SCHEMA)
            or data.get('frame') != 'louti_map' or data.get('map_id') != map_object.map_id
            or data.get('complete') is not True or not data.get('session_id')):
        raise ValueError('新轨迹不完整或不属于这张地图；不会退回旧轨迹')
    points = np.asarray(data.get('positions'), dtype=float)
    quaternions = np.asarray(data.get('orientations'), dtype=float)
    stamps = np.asarray(data.get('source_stamps'), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 200000
            or quaternions.shape != (len(points), 4) or stamps.shape != (len(points),)
            or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0.)):
        raise ValueError('新轨迹的位姿或时间连续性无效，不能跨过录制断点')
    profile = data.get('capture_profile', 'strict')
    if profile not in ('strict', 'resilient-v1'):
        raise ValueError('未知录制连续性配置')
    for index, dt in enumerate(np.diff(stamps)):
        check_recording_gap(float(dt), float(np.linalg.norm(points[index+1]-points[index])), profile)
    provenance = data.get('recording_alignment')
    if provenance is not None:
        from .patrol_localization import checked_transform
        if (not isinstance(provenance, dict) or provenance.get('mode') != 'initial_map_anchor'
                or provenance.get('anchor_verified') is not True
                or provenance.get('anchor_source_stamp') != stamps[0]):
            raise ValueError('新轨迹缺少已确认的起点坐标锚点')
        checked_transform(provenance.get('map_from_world'))
        counts = [provenance.get(key) for key in ('map_confirmed_samples', 'map_unconfirmed_samples')]
        if any(type(n) is not int or n < 0 for n in counts) or sum(counts) != len(points):
            raise ValueError('新轨迹的地图复核记录与采样数量不一致')
    check_start(map_object, points[0], quaternions[0])
    view = SimpleNamespace(trajectory=points, trajectory_quaternions=quaternions,
        metadata={'start_body_pose': {'position': points[0].tolist()}})
    replay = extract_survey_replay(view)
    preparation = data.get('prepared_route')
    if preparation is not None:
        from .taught_optimization import optimize_stair_route, ALGORITHM
        if not isinstance(preparation, dict) or preparation.get('algorithm') != ALGORITHM:
            raise ValueError('未知新轨迹优化版本')
        optimized, report = optimize_stair_route(replay)
        report['source_gap_repairs'] = source_gap_report(data)
        cached = np.asarray(preparation.get('points'), dtype=float)
        if (cached.shape != optimized.points.shape or not np.isfinite(cached).all()
                or not np.allclose(cached, optimized.points, atol=1e-9, rtol=0.)
                or not reports_match(preparation.get('report'), report)):
            raise ValueError('优化路线与原始录制不一致，请保留原文件重新检查')
        return optimized
    return replay


def reports_match(saved, computed):
    """Permit floating point roundoff between recording and replay machines."""
    if isinstance(computed, dict):
        return (isinstance(saved, dict) and saved.keys() == computed.keys()
                and all(reports_match(saved[k], v) for k, v in computed.items()))
    if isinstance(computed, list):
        return (isinstance(saved, list) and len(saved) == len(computed)
                and all(reports_match(a, b) for a, b in zip(saved, computed)))
    if isinstance(computed, float):
        return (type(saved) in (float, int) and math.isfinite(saved)
                and math.isclose(saved, computed, abs_tol=1e-8, rel_tol=1e-10))
    return type(saved) is type(computed) and saved == computed


def source_gap_report(data):
    """Only gaps already accepted by the recording continuity checks."""
    points, stamps = data['positions'], data['source_stamps']
    return [dict(after_frame=i, source_gap_sec=float(b-a),
                 endpoint_distance_m=float(np.linalg.norm(np.asarray(points[i+1])-points[i])))
            for i, (a, b) in enumerate(zip(stamps, stamps[1:])) if b-a > .8]


def check_recording_gap(dt, distance, profile):
    limit = 2. if profile == 'resilient-v1' else .8
    if not 0. < dt <= limit:
        raise ValueError(f'录制源时间中断或倒序（间隔 {dt:.3f}s，允许 {limit:g}s），不能补线跨过断点')
    if distance > .35:
        raise ValueError('录制位姿跳变超过 0.35 米，不能连接为路线')
    if dt > .8 and distance > .15:
        raise ValueError('恢复间隔内移动超过 15 厘米，不能确认漏采段形状；请保留记录')


def load_replay_route(map_object, path=None, *, forward_stairs=False):
    if not path:
        return extract_survey_replay(map_object)
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000_000:
        raise ValueError('新轨迹文件不存在或无效；不会使用旧轨迹')
    data = json.loads(path.read_text())
    replay = replay_from_record(map_object, data)
    # Validate the saved, versioned preparation BEFORE deriving an execution
    # copy. Never change its cache/schema or legacy, unprepared route behavior.
    if forward_stairs and data.get('prepared_route') is not None:
        from .stair_slips import prepare_forward_stairs
        return prepare_forward_stairs(replay)
    return replay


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
    def __init__(self, map_object, journal=None, *, resilient=False):
        self.map = map_object
        self.journal = journal
        self.session = None
        self.positions, self.orientations, self.stamps = [], [], []
        self.length = 0.
        self.fault = None
        self.provenance = None
        self.capture_profile = 'resilient-v1' if resilient else 'strict'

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
                distance = float(np.linalg.norm(pose[:3, 3]-self.positions[-1]))
                check_recording_gap(dt, distance, self.capture_profile)
                if dt > .8 and self.journal is not None:
                    self.journal.write(kind='bounded_receipt_gap', source_gap_sec=dt,
                                       endpoint_distance_m=distance)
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

    def save(self, path, *, optimize_stairs=False):
        if self.fault:
            raise ValueError(self.fault)
        data = dict(schema=SCHEMA, frame='louti_map', map_id=self.map.map_id,
            session_id=self.session, complete=True, positions=self.positions,
            orientations=self.orientations, source_stamps=self.stamps)
        if optimize_stairs or self.capture_profile != 'strict':
            # An old checkout must reject the new profile, not silently ignore
            # the prepared path and replay the raw backwards samples again.
            data['schema'] = PREPARED_SCHEMA
        if self.provenance is not None:
            data['recording_alignment'] = self.provenance
        if self.capture_profile != 'strict':
            data['capture_profile'] = self.capture_profile
        replay = replay_from_record(self.map, data)
        if optimize_stairs:
            from .taught_optimization import optimize_stair_route, ALGORITHM
            replay, report = optimize_stair_route(replay)
            report['source_gap_repairs'] = source_gap_report(data)
            data['prepared_route'] = dict(algorithm=ALGORITHM, points=replay.points.tolist(), report=report)
            replay_from_record(self.map, data)  # Verify the same path used at replay startup.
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
