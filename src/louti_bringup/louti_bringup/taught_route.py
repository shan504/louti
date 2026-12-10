"""Named continuous teaching routes, bound to an unchanged saved map."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .geometry import transform
from .survey_replay import extract_survey_replay


SCHEMA = 'louti-taught-route-v1'


def recording_blocker(state, map_id, now, ros_now):
    row = state['status']
    if state['armed'] or now-state['armed_rx'] > .5:
        return '运动门控未确认禁用'
    if not state['live'] or now-state['live_rx'] > .5:
        return '实时机身定位无效或状态过期'
    if state['body'] is None or not -.1 <= ros_now-state['body_stamp'] <= .7 or now-state['body_rx'] > .7:
        return '等待新鲜机身位姿'
    if (not row.get('valid') or now-state['status_rx'] > .5
            or row.get('map_id') != map_id or row.get('session_id') != state['session']
            or not row.get('calibration_verified')):
        return '地图定位未就绪：'+str(row.get('reason', '等待地图匹配'))
    if state['alignment'] is None or now-state['alignment_rx'] > .5:
        return '等待地图坐标变换'
    return ''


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
    def __init__(self, map_object):
        self.map = map_object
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

    def save(self, path):
        if self.fault:
            raise ValueError(self.fault)
        data = dict(schema=SCHEMA, frame='louti_map', map_id=self.map.map_id,
            session_id=self.session, complete=True, positions=self.positions,
            orientations=self.orientations, source_stamps=self.stamps)
        replay = replay_from_record(self.map, data)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation: old routes and map files are never overwritten.
        with path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n')
        return replay
