"""Seeded full-SE(3) scan-to-saved-map localization for the indoor project.

This is bounded, trimmed point-to-point ICP, NOT GICP.  The independent farm
implementation was read as an architectural reference (pinned farm commit
3e983595610eb91096babf836774110aa48463ff); no farm files are imported or changed.
In particular, work is bounded away from ROS callbacks, repeated confirmations
are required, and an accepted registration is not permission to move.
"""
from dataclasses import dataclass, field
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from scipy.spatial import cKDTree

from .geometry import imu_from_lidar, load_mount, matrix_quaternion, transform


MAP_FRAME = 'louti_map'
WORLD_FRAME = 'louti_world'


def tracking_correction_limits(profile='patrol'):
    """One bounded correction budget shared by matching and locked replay."""
    if profile == 'replay':
        return .30, math.radians(10)
    if profile == 'patrol':
        return .20, math.radians(6)
    raise ValueError('Unknown localization runtime profile')


def operator_reason(reason, *, tracking=False):
    """Keep acceptance logic unchanged while making operator failures actionable."""
    if tracking:
        # A saved-start seed is used only once. After a verified alignment, a
        # rejection concerns the current scan, not the robot's start placement.
        current = {
            'Insufficient scan/map overlap': '当前位置的扫描与旧地图重叠不足。',
            'Insufficient robust correspondences': '当前位置的扫描与旧地图有效对应点不足。',
            'Registration overlap or residual failed quality limits': '当前位置与旧地图的匹配质量未达标。',
            'Registration correction exceeds seeded pose limits': '当前位置匹配要求的修正超过跟踪范围。',
            'Too few saved map points near the initial pose': '当前位置附近的旧地图点不足。',
            'Insufficient stable map surfaces for localization': '当前位置附近的稳定地图表面不足。',
            'Map geometry is underconstrained; use a corner/landmark seed': '当前位置的地图结构不足以约束全部定位方向。',
            'Registration uncertainty exceeds localization limits': '当前位置的地图匹配不确定性过高。',
        }
        if reason in current:
            return current[reason]
    translations = {
        'Select a floor and set the initial robot pose': '尚未设置初始位置：选择机器狗当前所在楼层，再设置当前位置和朝向。',
        'New LIO session; set initial pose in saved map': '建图会话已更新，请在保存地图上重新设置机器狗当前位置和朝向。',
        'Explicit initial pose is required': '尚未接收到初始位姿，请先设置机器狗当前位置和朝向。',
        'Stop the mission before changing initial pose': '任务已锁定定位，请先停止巡检，再重新设置初始位姿。',
        'Wait for fresh live LIO before setting initial pose': '实时定位尚未就绪或已过期；等实时定位恢复后，再次设置当前位置和朝向。',
        'Initial pose must be converted to louti_map body coordinates': '初始位姿参考系错误，请在右侧楼层导航窗口设置。',
        'Initial pose must identify exactly one mapped floor at body height': '初始位姿高度与楼层不匹配或楼层有歧义，请选择机器狗当前实际所在楼层。',
        'Initial pose contradicts live gravity/body orientation': '初始朝向与实时机身姿态冲突，请在平稳站立时重新设置当前位置和朝向。',
        'Confirming the selected floor and initial pose with three scans': '已接收初始位姿，正在用连续三帧雷达确认地图定位。',
        'Too few saved map points near the initial pose': '所选初始位置附近地图点不足，请在实际当前位置附近的有效地图上重新设置。',
        'Too few current scan points': '当前有效雷达点不足，等待实时点云恢复。',
        'Insufficient scan/map overlap': '当前扫描与地图重叠不足，请核对楼层、当前位置和箭头朝向。',
        'Insufficient robust correspondences': '地图匹配有效对应点不足，请核对初始位置和朝向。',
        'Registration overlap or residual failed quality limits': '地图匹配质量未达标，请核对楼层、当前位置和箭头朝向。',
        'Registration correction exceeds seeded pose limits': '匹配位置与所设初始位姿偏差过大，请更准确地设置当前位置和朝向。',
        'Insufficient stable map surfaces for localization': '附近可用于定位的稳定墙面或地面不足，请在有清晰结构的位置初始化。',
        'Map geometry is underconstrained; use a corner/landmark seed': '附近地图结构不足以可靠定位，请在墙角或明显地标附近初始化。',
        'Registration uncertainty exceeds localization limits': '地图匹配不确定性过高，尚不能用于导航。',
        'Registration deadline exceeded': '地图匹配计算超时，定位尚未确认。',
        'Registration result arrived too late': '地图匹配结果返回过晚，已拒绝该结果。',
        'Frozen map alignment no longer agrees with current scan': '当前扫描与已锁定地图定位不一致，需要停止后重新确认定位。',
        'Saved-map localization audit or live sensor data is stale': '地图匹配或实时传感器数据已过期，等待连续三帧重新确认。',
        'Current scan is stale or has an unexpected frame': '当前雷达点云过期或参考系错误。',
        'Current body odometry is stale': '当前机身定位已过期，等待实时定位恢复。',
        'Saved map start body pose is missing or invalid': '地图没有有效的原始起点位置和朝向，不能用坐标零点替代，请检查该地图导入结果。',
        'Saved-start initialization requires verified sensor calibration': '保存地图与当前传感器标定尚未核对，不能使用保存起点初始化。',
        'ready': '定位已就绪，可以添加目标并准备巡检。',
        'ready; alignment frozen for mission': '定位已就绪，当前地图定位已为巡检锁定。',
    }
    if reason in translations:
        return translations[reason]
    for prefix, label in (('Confirming localization: ', '正在确认地图定位：'),
                          ('Reconfirming frozen alignment: ', '正在重新确认已锁定定位：')):
        if reason.startswith(prefix):
            return label+reason[len(prefix):].replace(' scans', ' 帧')
    if reason.startswith('Registration failed: '):
        return '地图匹配程序错误：'+reason[len('Registration failed: '):]
    return '定位未就绪：'+reason


@dataclass
class SeedReceipt:
    received_count: int = 0
    accepted_count: int = 0
    received_at: float | None = None
    status: str = 'absent'
    error: str | None = None

    def received(self, now):
        self.received_count += 1
        self.received_at, self.status, self.error = now, 'received', None

    def accepted(self):
        self.accepted_count += 1
        self.status, self.error = 'accepted', None

    def rejected(self, reason):
        self.status, self.error = 'rejected', str(reason)


def operator_feedback(tracker, receipt, now, *, valid, body_present, live_valid,
                      cloud_age, odom_age, registration_running, last_match=None,
                      initial_pose_mode='manual', initial_pose_source='manual',
                      odom_timeout=.30, cloud_timeout=.55):
    """Expose which input is missing instead of a silent false validity flag."""
    waiting = []
    if tracker.session is None:
        waiting.append('session')
    if not body_present or not -.10 <= odom_age <= odom_timeout:
        waiting.append('body_odometry')
    if not live_valid:
        waiting.append('live_localization')
    if tracker.seed is None:
        waiting.append('initial_pose')
    if not -.10 <= cloud_age <= cloud_timeout:
        waiting.append('lidar_cloud')
    detail = tracker.reason
    audit_stale = tracker.matrix is not None and not 0 <= now-tracker.accepted_at <= 1.8
    if not valid and audit_stale:
        waiting.append('map_registration')
        # Audit expiry is a symptom. Preserve the latest actual rejection or
        # confirmation progress instead of hiding it behind a generic timeout.
        if last_match is not None and not last_match.accepted:
            detail = last_match.reason
        elif detail in ('ready', 'ready; alignment frozen for mission'):
            detail = 'Saved-map localization audit or live sensor data is stale'
    if valid:
        phase, reason = 'ready', operator_reason(detail)
    elif receipt.error is not None:
        phase, detail = 'seed_rejected', receipt.error
        reason = '初始位姿未接受：'+operator_reason(detail)
    elif tracker.session is None:
        phase, reason = 'waiting_session', '等待室内建图会话；请确认 Elevator-LIO 已启动。'
    elif 'body_odometry' in waiting or 'live_localization' in waiting:
        phase, reason = 'waiting_lio', '等待新鲜有效的实时机身定位；当前不能确认地图位置。'
    elif tracker.seed is None:
        phase, reason = 'waiting_seed', operator_reason('Select a floor and set the initial robot pose')
        if initial_pose_mode == 'saved-start' and initial_pose_source == 'saved_start':
            reason = ('当前任务已锁定，请先停止任务，随后自动使用保存起点初始化。'
                      if tracker.locked else
                      '等待自动使用该地图记录的起点位置和朝向初始化，无需点击初始位姿。')
    elif 'lidar_cloud' in waiting:
        phase, reason = 'waiting_cloud', '已接受初始位姿，等待新鲜雷达点云进行地图匹配。'
    elif tracker.matrix is None and last_match is None and not registration_running:
        phase, reason = 'matching', '已接受初始位姿，等待下一帧雷达启动地图匹配。'
    elif ((last_match is not None and not last_match.accepted)
          or detail == 'Frozen map alignment no longer agrees with current scan'):
        phase, reason = 'registration_rejected', operator_reason(detail, tracking=tracker.matrix is not None)
        if last_match is not None and not last_match.accepted:
            reason += match_failure_summary(last_match)
        if detail == 'Frozen map alignment no longer agrees with current scan' and tracker.alignment_audit:
            audit = tracker.alignment_audit
            reason += (f" 实际修正 {audit['translation_m']:.3f} m / {audit['rotation_deg']:.1f}°；"
                       f"允许 {audit['translation_limit_m']:.3f} m / {audit['rotation_limit_deg']:.1f}°。")
        if registration_running:
            reason += ' 正在重试匹配。'
    elif len(tracker.confirmations):
        phase, reason = 'confirming', operator_reason(detail)
    elif audit_stale:
        phase, reason = 'registration_rejected', operator_reason(detail)
    elif registration_running:
        phase, reason = 'matching', '已接受初始位姿，正在匹配当前扫描和保存地图。'
    else:
        phase, reason = 'registration_rejected', operator_reason(detail)
    if initial_pose_source == 'saved_start':
        if phase in ('matching', 'confirming'):
            reason = ('已自动采用该地图记录的起点位置和朝向。' if tracker.matrix is None
                      else '正在复核当前位置与旧地图的对应关系。')+reason
        elif phase == 'waiting_lio':
            reason = ('等待新鲜有效的实时机身定位，恢复后自动使用保存起点初始化，无需点击初始位姿。'
                      if tracker.seed is None else
                      '已按保存起点初始化；等待新鲜有效的实时机身定位恢复，再继续核对地图定位。')
        if tracker.matrix is None:
            reason = reason.replace('请核对楼层、当前位置和箭头朝向', '请确认机器狗位于建图起点且朝向一致')
            reason = reason.replace('请核对初始位置和朝向', '请确认机器狗位于建图起点且朝向一致')
    return {
        'phase': phase, 'reason': reason, 'reason_detail': detail,
        'seed_present': tracker.seed is not None, 'seed_status': receipt.status,
        'seed_received_count': receipt.received_count, 'seed_accepted_count': receipt.accepted_count,
        'seed_error': operator_reason(receipt.error) if receipt.error else None,
        'seed_error_detail': receipt.error,
        'seed_received_age_sec': max(0., now-receipt.received_at) if receipt.received_at is not None else None,
        'confirmations': len(tracker.confirmations), 'waiting_for': waiting,
        'registration_audit_stale': audit_stale,
        'last_match_accepted': bool(last_match.accepted) if last_match else None,
        'last_match_reason_detail': last_match.reason if last_match else None,
        'alignment_audit': tracker.alignment_audit,
        'initial_pose_mode': initial_pose_mode, 'initial_pose_source': initial_pose_source,
    }


def cloud_header(raw):
    """CDR1 PointCloud2 Header only; no conversion of the large point array."""
    if not isinstance(raw, bytes) or len(raw) < 17 or raw[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Invalid CDR1 PointCloud2 header')
    endian = '<' if raw[:2] == b'\x00\x01' else '>'
    seconds, nanoseconds, size = struct.unpack_from(endian+'iII', raw, 4)
    if seconds < 0 or not 0 <= nanoseconds < 1000000000 or not 1 <= size <= 1024 or 16+size > len(raw):
        raise ValueError('Invalid cloud timestamp or frame length')
    frame = raw[16:16+size]
    if frame[-1] != 0 or b'\x00' in frame[:-1]:
        raise ValueError('Invalid cloud frame')
    if frame[:-1] != WORLD_FRAME.encode():
        raise ValueError('Unexpected cloud coordinate frame')
    return seconds+nanoseconds*1e-9


def checked_transform(value):
    out = np.asarray(value, dtype=float)
    if (out.shape != (4, 4) or not np.isfinite(out).all()
            or not np.allclose(out[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-5)
            or abs(np.linalg.det(out[:3, :3])-1.) > 1e-5):
        raise ValueError('Expected a finite rigid transform')
    return out.copy()


def apply_transform(points, value):
    return np.asarray(points)[:, :3] @ value[:3, :3].T + value[:3, 3]


def transform_difference(a, b, body_position=None):
    a, b = checked_transform(a), checked_transform(b)
    p = np.zeros(3) if body_position is None else np.asarray(body_position, dtype=float)
    distance = np.linalg.norm(a[:3, :3] @ p + a[:3, 3] - b[:3, :3] @ p - b[:3, 3])
    angle = math.acos(float(np.clip((np.trace(a[:3, :3].T @ b[:3, :3])-1.)/2., -1., 1.)))
    return float(distance), float(angle)


def bounded_voxels(points, voxel, limit):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('Expected XYZ points')
    points = points[np.isfinite(points[:, :3]).all(axis=1), :3]
    if not len(points):
        return np.empty((0, 3))
    _, indexes = np.unique(np.floor(points/voxel).astype(np.int64), axis=0, return_index=True)
    points = points[np.sort(indexes)]
    if len(points) > limit:
        points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
    return np.ascontiguousarray(points)


def rigid_fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, b-rotation @ a
    return out


def seed_alignment(map_body, world_body, floors, body_height):
    """Require an explicit unambiguous floor seed; never guess a floor from XY."""
    map_body, world_body = checked_transform(map_body), checked_transform(world_body)
    z = float(map_body[2, 3])
    matching = [floor for floor in floors
                if abs(z-float(floor.get('body_z', float(floor['z'])+body_height))) <= .40]
    if len(matching) != 1:
        raise ValueError('Initial pose must identify exactly one mapped floor at body height')
    result = map_body @ np.linalg.inv(world_body)
    # Saved and live LIO worlds are gravity aligned. A contradictory 2D seed
    # must not silently tilt the saved building relative to gravity.
    tilt = math.acos(float(np.clip(result[2, 2], -1., 1.)))
    if tilt > math.radians(12):
        raise ValueError('Initial pose contradicts live gravity/body orientation')
    return checked_transform(result), str(matching[0]['id'])


def validate_calibration(metadata, live_imu_lidar, live_body_lidar):
    """A saved body trajectory must use exactly this robot's live sensor mount."""
    calibration = metadata.get('calibration', {})
    for key, expected in (('imu_from_lidar', live_imu_lidar),
                          ('lidar_from_body', np.linalg.inv(live_body_lidar))):
        if key not in calibration:
            raise ValueError('Saved map lacks its actual sensor calibration: '+key)
        saved = checked_transform(calibration[key])
        if not np.allclose(saved, checked_transform(expected), atol=1e-5, rtol=0.):
            raise ValueError('Saved map calibration differs from live hardware: '+key)


class SavedStartSeeder:
    """Opt-in stored-start assumption, once per live session, never map validity.

    The operator states that each run starts at this map's recorded physical
    position and heading. That supplies only the ICP candidate; registration
    still has to pass the normal three-scan quality checks before use.
    """
    def __init__(self, metadata, floors, body_height, *, mode='manual', calibration_verified=False):
        if mode not in ('manual', 'saved-start'):
            raise ValueError('Unknown initial pose mode')
        self.metadata, self.floors, self.body_height = metadata, floors, body_height
        self.mode, self.calibration_verified = mode, calibration_verified
        self.attempted_sessions, self.manual_sessions = set(), set()

    def manual_override(self, session):
        if session is not None:
            self.manual_sessions.add(session)

    def maybe_seed(self, tracker, receipt, now, *, world_body, live_valid, odom_age, odom_timeout=.30):
        session = tracker.session
        if (self.mode != 'saved-start' or session is None or session in self.attempted_sessions
                or session in self.manual_sessions or tracker.seed is not None or tracker.locked
                or world_body is None or not live_valid or not -.10 <= odom_age <= odom_timeout):
            return None
        # Mark the session before validation too: malformed metadata must not
        # repeatedly reset state or drown diagnostics in automatic retry logs.
        self.attempted_sessions.add(session)
        receipt.received(now)
        try:
            if not self.calibration_verified:
                raise ValueError('Saved-start initialization requires verified sensor calibration')
            try:
                start = self.metadata['start_body_pose']
                saved_body = transform(start['position'], start['orientation'])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('Saved map start body pose is missing or invalid') from exc
            seed, floor = seed_alignment(saved_body, world_body, self.floors, self.body_height)
            tracker.set_seed(seed)
            receipt.accepted()
            return floor
        except (ValueError, TypeError) as exc:
            receipt.rejected(str(exc))
            tracker.reason = str(exc)
            return None


@dataclass
class Match:
    accepted: bool
    matrix: np.ndarray
    reason: str
    fitness: float = 0.
    rmse: float = math.inf
    correspondences: int = 0
    condition_ratio: float = math.nan
    position_std_m: float = math.inf
    rotation_std_rad: float = math.inf
    source_count: int = 0
    target_count: int = 0
    correction_m: float = math.nan
    correction_rad: float = math.nan
    map_index_count: int = 0


def match_failure_summary(match):
    """Report measurements already used by ICP, never infer missing metrics."""
    if match.reason == 'Registration overlap or residual failed quality limits':
        failed = []
        if match.fitness < .55:
            failed.append(f'重叠率 {match.fitness:.1%} < 55%')
        if match.correspondences < 150:
            failed.append(f'对应点 {match.correspondences} < 150')
        if not math.isfinite(match.rmse) or match.rmse > .10:
            failed.append(f'匹配误差 {match.rmse:.3f} m > 0.100 m' if math.isfinite(match.rmse)
                          else '匹配误差不可用')
        return ' 未通过：'+'；'.join(failed) if failed else ''
    if match.reason == 'Registration correction exceeds seeded pose limits':
        if math.isfinite(match.correction_m) and math.isfinite(match.correction_rad):
            return f' 本次修正 {match.correction_m:.3f} m / {math.degrees(match.correction_rad):.1f}°。'
    return ''


class ICPMatcher:
    """Local seeded queries on one bounded voxel map index; no NxM array.

    Do not decimate a 16 m multi-floor neighborhood to 45k arbitrary points:
    that creates holes and a sampling-dependent P2P residual even when the scan
    is correctly aligned. The existing <=600k voxel index is already in memory.
    Query it directly and admit correspondences only inside the local region.
    """
    def __init__(self, points, *, max_source=6000, runtime_profile='patrol'):
        self.tracking_limits = tracking_correction_limits(runtime_profile)
        self.points = bounded_voxels(points, .10, 600000)
        if len(self.points) < 150:
            raise ValueError('Saved map has too few finite localization points')
        self.tree = cKDTree(self.points)
        self.max_source = int(max_source)
        self.center = None
        self.local_mask = np.zeros(len(self.points), dtype=bool)
        self.local_count = 0

    def _submap(self, center):
        if self.center is None or np.linalg.norm(center-self.center) > 1.5:
            indexes = self.tree.query_ball_point(center, 16.)
            if len(indexes) < 150:
                raise ValueError('Too few saved map points near the initial pose')
            self.local_mask.fill(False)
            self.local_mask[indexes] = True
            self.local_count = len(indexes)
            self.center = center.copy()
        return self.points, self.tree

    def align(self, world_points, guess, world_body, *, tracking=False, deadline_sec=1.2):
        started = time.monotonic()
        guess, world_body = checked_transform(guess), checked_transform(world_body)
        result = Match(False, guess, 'registration not completed')
        try:
            source = np.asarray(world_points, dtype=float)[:, :3]
            distance = np.linalg.norm(source-world_body[:3, 3], axis=1)
            source = source[np.isfinite(source).all(axis=1) & (distance > .45) & (distance < 14.)]
            source = bounded_voxels(source, .10, self.max_source)
            result.source_count = len(source)
            if len(source) < 150:
                raise ValueError('Too few current scan points')
            center = (guess @ world_body)[:3, 3]
            target, tree = self._submap(center)
            result.target_count = self.local_count
            result.map_index_count = len(target)
            value = guess.copy()
            stages = ((.25, .65, 12), (.13, .30, 10), (.10, .18, 8))
            if tracking:
                stages = ((.15, .30, 10), (.10, .18, 8))
            for voxel, correspondence, iterations in stages:
                stage_source = bounded_voxels(source, voxel, self.max_source)
                for _ in range(iterations):
                    if time.monotonic()-started > deadline_sec:
                        raise ValueError('Registration deadline exceeded')
                    mapped = apply_transform(stage_source, value)
                    distances, indexes = tree.query(mapped, k=1, workers=1)
                    mask = (distances < correspondence) & self.local_mask[indexes]
                    if mask.sum() < 100 or mask.mean() < .25:
                        raise ValueError('Insufficient scan/map overlap')
                    # Trim the furthest fifth; dynamic returns cannot dominate.
                    threshold = min(correspondence, float(np.quantile(distances[mask], .80)))
                    keep = mask & (distances <= threshold)
                    if keep.sum() < 80:
                        raise ValueError('Insufficient robust correspondences')
                    step = rigid_fit(mapped[keep], target[indexes[keep]])
                    value = step @ value
                    displacement, angle = transform_difference(np.eye(4), step, center)
                    if displacement < .0005 and angle < .0005:
                        break
            mapped = apply_transform(source, value)
            distances, indexes = tree.query(mapped, k=1, workers=1)
            keep = (distances < .18) & self.local_mask[indexes]
            result.matrix = checked_transform(value)
            result.fitness = float(keep.mean())
            result.correspondences = int(keep.sum())
            result.rmse = float(np.sqrt(np.mean(distances[keep]**2))) if keep.any() else math.inf
            moved, angle = transform_difference(guess, value, world_body[:3, 3])
            result.correction_m, result.correction_rad = moved, angle
            if result.fitness < .55 or result.correspondences < 150 or result.rmse > .10:
                raise ValueError('Registration overlap or residual failed quality limits')
            position_limit, rotation_limit = self.tracking_limits if tracking else (.85, math.radians(20))
            if moved > position_limit or angle > rotation_limit:
                raise ValueError('Registration correction exceeds seeded pose limits')
            # Compute point-to-plane information only as an observability test.
            # P2P covariance alone incorrectly appears confident on a flat wall.
            matched = target[indexes[keep]][::max(1, int(keep.sum())//1800)]
            nn_distance, neighbors = tree.query(matched, k=16, workers=1)
            neighborhoods = target[neighbors]
            centered = neighborhoods-neighborhoods.mean(axis=1, keepdims=True)
            covariance = np.einsum('nki,nkj->nij', centered, centered)/16.
            eigenvalues, axes = np.linalg.eigh(covariance)
            planar = ((nn_distance[:, -1] < .9) & (eigenvalues[:, 1] > 1e-5)
                      & (eigenvalues[:, 0] < .25*eigenvalues[:, 1]))
            normals = axes[planar, :, 0]
            locations = matched[planar]-center
            if len(normals) < 100:
                raise ValueError('Insufficient stable map surfaces for localization')
            jacobian = np.column_stack((normals, np.cross(locations, normals)))
            information = jacobian.T @ jacobian/len(jacobian)
            spectrum = np.linalg.eigvalsh(information)
            result.condition_ratio = float(spectrum[0]/max(spectrum[-1], 1e-12))
            if result.condition_ratio < 1e-5:
                raise ValueError('Map geometry is underconstrained; use a corner/landmark seed')
            residual_variance = max(result.rmse**2, .02**2)
            covariance = np.linalg.inv(information*len(jacobian))*residual_variance
            result.position_std_m = float(np.sqrt(np.max(np.diag(covariance)[:3])))
            result.rotation_std_rad = float(np.sqrt(np.max(np.diag(covariance)[3:])))
            if result.position_std_m > .08 or result.rotation_std_rad > math.radians(3):
                raise ValueError('Registration uncertainty exceeds localization limits')
            if time.monotonic()-started > deadline_sec:
                raise ValueError('Registration deadline exceeded')
            result.accepted, result.reason = True, 'accepted trimmed ICP with observable geometry'
        except (ValueError, np.linalg.LinAlgError) as exc:
            result.reason = str(exc)
        return result


@dataclass
class AlignmentTracker:
    """Confirmation and generation state independent of ROS and robot control."""
    seed: np.ndarray | None = None
    matrix: np.ndarray | None = None
    session: str | None = None
    generation: int = 0
    locked: bool = False
    valid: bool = False
    reason: str = 'Select a floor and set the initial robot pose'
    accepted_at: float = -math.inf
    confirmations: deque = field(default_factory=lambda: deque(maxlen=3))
    runtime_profile: str = 'patrol'
    alignment_audit: dict | None = None

    def __post_init__(self):
        tracking_correction_limits(self.runtime_profile)

    @property
    def locked_limits(self):
        if self.runtime_profile == 'replay':
            return tracking_correction_limits(self.runtime_profile)
        return .10, math.radians(3)

    def set_session(self, value):
        if value != self.session:
            self.session = value
            self.seed = self.matrix = None
            self.alignment_audit = None
            self.valid = False
            self.generation += 1
            self.confirmations.clear()
            self.reason = 'New LIO session; set initial pose in saved map'

    def set_seed(self, value):
        if self.locked:
            raise ValueError('Stop the mission before changing initial pose')
        self.seed, self.matrix = checked_transform(value), None
        self.alignment_audit = None
        self.valid, self.accepted_at = False, -math.inf
        self.confirmations.clear()
        self.generation += 1
        self.reason = 'Confirming the selected floor and initial pose with three scans'

    def accept(self, result, now, body_position):
        self.alignment_audit = None
        if not result.accepted:
            self.valid = False
            self.confirmations.clear()
            self.reason = result.reason
            return False
        if self.seed is None:
            self.reason = 'Explicit initial pose is required'
            return False
        if self.matrix is not None and self.locked:
            distance, angle = transform_difference(self.matrix, result.matrix, body_position)
            position_limit, rotation_limit = self.locked_limits
            self.alignment_audit = dict(translation_m=float(distance), rotation_deg=math.degrees(angle),
                translation_limit_m=position_limit, rotation_limit_deg=math.degrees(rotation_limit))
            if distance > position_limit or angle > rotation_limit:
                self.valid = False
                self.reason = 'Frozen map alignment no longer agrees with current scan'
                self.confirmations.clear()
                return False
            if not self.valid:
                self.confirmations.append(result.matrix.copy())
                if len(self.confirmations) < 3:
                    self.reason = 'Reconfirming frozen alignment: %d/3 scans' % len(self.confirmations)
                    return False
            self.valid, self.accepted_at, self.reason = True, now, 'ready; alignment frozen for mission'
            return True
        if self.confirmations:
            distance, angle = transform_difference(self.confirmations[-1], result.matrix, body_position)
            if distance > .06 or angle > math.radians(2):
                self.confirmations.clear()
        self.confirmations.append(result.matrix.copy())
        self.valid = False
        if len(self.confirmations) < 3:
            self.reason = 'Confirming localization: %d/3 scans' % len(self.confirmations)
            return False
        if self.matrix is None or transform_difference(self.matrix, result.matrix, body_position)[0] > .001 or transform_difference(self.matrix, result.matrix)[1] > .001:
            self.matrix = result.matrix.copy()
            self.generation += 1
        self.seed = self.matrix.copy()
        self.valid, self.accepted_at, self.reason = True, now, 'ready'
        return True

    def current(self, now, *, cloud_age, odom_age, live_valid, odom_timeout=.30, cloud_timeout=.55):
        fresh = (live_valid and 0 <= now-self.accepted_at <= 1.8
                 and -.10 <= cloud_age <= cloud_timeout and -.10 <= odom_age <= odom_timeout)
        if self.valid and not fresh:
            self.valid = False
            self.confirmations.clear()
            self.reason = 'Saved-map localization audit or live sensor data is stale'
        return bool(self.valid and self.matrix is not None and fresh)


def spin_and_cleanup_localizer(node, ros, invalid_message):
    """ROS signal shutdown may invalidate context before spin wakes up."""
    try:
        try:
            ros.spin(node)
        except KeyboardInterrupt:
            pass
        except Exception:
            # Do not hide real runtime failures while ROS is still alive.
            if ros.ok():
                raise
    finally:
        try:
            if ros.ok():
                try:
                    node.valid_pub.publish(invalid_message)
                except Exception:
                    if ros.ok():
                        raise
        finally:
            node.worker.shutdown(wait=False, cancel_futures=True)
            node.destroy_node()
            if ros.ok():
                ros.shutdown()


def main(args=None):
    """Read-only map localization; this node has no velocity/arm publisher."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Bool, String
    from tf2_msgs.msg import TFMessage
    from display_core import decode_cloud
    from .patrol_map import PatrolMap
    from .configuration import robot_config
    from .sensor_timing import sensor_timing
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--config', default='/project-config/local/robot.yaml')
    parser.add_argument('--runtime-profile', choices=('patrol', 'replay'), default='patrol')
    parser.add_argument('--initial-pose-mode', choices=('manual', 'saved-start'), default='manual',
                        help='saved-start assumes placement at the selected map\'s recorded start; ICP still verifies')
    options, ros_args = parser.parse_known_args(args)
    archive = PatrolMap(Path(options.map))
    cfg = robot_config(options.config)
    timing = sensor_timing(options.runtime_profile)
    mapping = yaml.safe_load(Path(cfg['fastlio_config_file']).read_text())['/**']['ros__parameters']['mapping']
    validate_calibration(archive.metadata,
        imu_from_lidar(mapping['extrinsic_T'], mapping['extrinsic_R']),
        load_mount(cfg['body_from_lidar_file']))
    rclpy.init(args=ros_args)

    class Localizer(Node):
        def __init__(self):
            super().__init__('louti_patrol_localizer')
            self.tracker = AlignmentTracker(runtime_profile=options.runtime_profile)
            self.matcher = ICPMatcher(archive.cloud, runtime_profile=options.runtime_profile)
            position_limit, rotation_limit = self.tracker.locked_limits
            self.get_logger().info(f'MAP_ALIGNMENT_LIMIT: {options.runtime_profile} 锁定地图复核范围 '
                f'{position_limit:.2f} m / {math.degrees(rotation_limit):.1f}°；匹配质量检查仍启用。')
            self.get_logger().info('MAP_ICP_TARGET: 使用完整体素地图索引的 16 m 局部对应点，'
                f'不再抽稀至 45000 点；索引 {len(self.matcher.points)} 点；RMSE 门限 0.100 m。')
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bounded_map_icp')
            self.future, self.job = None, None
            self.pending = None
            self.body, self.body_stamp, self.body_rx = None, 0., -math.inf
            self.cloud_stamp, self.cloud_rx = 0., -math.inf
            self.live_valid, self.live_valid_rx = False, -math.inf
            self.armed, self.mission_active = False, False
            self.last_schedule, self.latest_match = -math.inf, None
            self.selected_floor = None
            self.seed_receipt = SeedReceipt()
            self.saved_start = SavedStartSeeder(archive.metadata, archive.floors, archive.body_height,
                mode=options.initial_pose_mode, calibration_verified=True)
            self.initial_pose_source = 'saved_start' if options.initial_pose_mode == 'saved-start' else 'manual'
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.valid_pub = self.create_publisher(Bool, '/louti/patrol/localization_valid', 10)
            self.status_pub = self.create_publisher(String, '/louti/patrol/localization_status', 10)
            self.alignment_pub = self.create_publisher(TransformStamped, '/louti/patrol/alignment', latched)
            self.tf_pub = self.create_publisher(TFMessage, '/louti/patrol/tf', latched)
            self.create_subscription(String, '/louti/session_id', self.on_session, latched)
            self.create_subscription(Odometry, '/louti/body_odom', self.on_body, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, '/louti/lio/cloud_registered', self.on_cloud,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT), raw=True)
            self.create_subscription(Bool, '/louti/localization_valid', self.on_live_valid, 10)
            self.create_subscription(Bool, '/louti/armed', self.on_armed, 10)
            self.create_subscription(Bool, '/louti/patrol/mission_active', self.on_mission, latched)
            self.create_subscription(PoseWithCovarianceStamped, '/louti/patrol/initialpose_map', self.on_seed, 10)
            self.create_timer(.10, self.tick)

        def ros_seconds(self):
            return self.get_clock().now().nanoseconds*1e-9

        @staticmethod
        def seconds(stamp):
            return stamp.sec+stamp.nanosec*1e-9

        def on_session(self, msg):
            if msg.data != self.tracker.session:
                self.tracker.set_session(msg.data)
                self.pending, self.body = None, None
                self.latest_match = None
                self.seed_receipt = SeedReceipt()
                self.selected_floor = None
                self.initial_pose_source = 'saved_start' if options.initial_pose_mode == 'saved-start' else 'manual'

        def on_body(self, msg):
            if msg.header.frame_id != WORLD_FRAME:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            try:
                self.body = transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                self.body_stamp, self.body_rx = self.seconds(msg.header.stamp), time.monotonic()
            except ValueError:
                self.body = None

        def on_cloud(self, raw):
            try:
                self.cloud_stamp, self.cloud_rx = cloud_header(raw), time.monotonic()
                self.pending = (raw, self.cloud_rx)
            except ValueError as exc:
                self.pending = None
                self.cloud_stamp = 0.
                self.tracker.valid, self.tracker.reason = False, str(exc)

        def on_live_valid(self, msg):
            self.live_valid, self.live_valid_rx = bool(msg.data), time.monotonic()

        def on_armed(self, msg):
            self.armed = bool(msg.data)
            self.tracker.locked = self.armed or self.mission_active

        def on_mission(self, msg):
            self.mission_active = bool(msg.data)
            self.tracker.locked = self.armed or self.mission_active

        def on_seed(self, msg):
            self.saved_start.manual_override(self.tracker.session)
            self.initial_pose_source = 'manual'
            self.seed_receipt.received(time.monotonic())
            try:
                if msg.header.frame_id != MAP_FRAME:
                    raise ValueError('Initial pose must be converted to louti_map body coordinates')
                if (self.tracker.session is None or self.body is None or not self.live_valid
                        or not -.1 <= self.ros_seconds()-self.body_stamp <= timing.odom):
                    raise ValueError('Wait for fresh live LIO before setting initial pose')
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                seed, floor = seed_alignment(transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w]),
                    self.body, archive.floors, archive.body_height)
                self.tracker.set_seed(seed)
                self.selected_floor = floor
                self.pending = None
                self.latest_match = None
                self.seed_receipt.accepted()
            except ValueError as exc:
                self.seed_receipt.rejected(str(exc))
                self.get_logger().warning(str(exc))

        def tick(self):
            now, ros_now = time.monotonic(), self.ros_seconds()
            floor = self.saved_start.maybe_seed(self.tracker, self.seed_receipt, now,
                world_body=self.body, live_valid=self.live_valid and now-self.live_valid_rx < .5,
                odom_age=ros_now-self.body_stamp, odom_timeout=timing.odom)
            if floor is not None:
                self.selected_floor, self.initial_pose_source = floor, 'saved_start'
                self.pending, self.latest_match = None, None
                self.get_logger().info('已采用保存地图的原始起点位置和朝向，等待三帧地图匹配确认；未启用运动。')
            if self.future is not None and self.future.done():
                try:
                    result = self.future.result()
                    generation, session, submitted, body = self.job
                    if generation == self.tracker.generation and session == self.tracker.session:
                        self.latest_match = result
                        if now-submitted > 1.5:
                            result.accepted, result.reason = False, 'Registration result arrived too late'
                        was_valid = self.tracker.valid
                        self.tracker.accept(result, now, body[:3, 3])
                        if was_valid and not self.tracker.valid:
                            def measurement(value):
                                return float(value) if math.isfinite(value) else None
                            self.get_logger().warning('MAP_ALIGNMENT_REJECT '+json.dumps({
                                'reason': self.tracker.reason, 'match_accepted': result.accepted,
                                'fitness': measurement(result.fitness), 'rmse_m': measurement(result.rmse),
                                'correction_m': measurement(result.correction_m),
                                'correction_deg': measurement(math.degrees(result.correction_rad)),
                                'alignment_audit': self.tracker.alignment_audit,
                            }, ensure_ascii=False, allow_nan=False))
                except Exception as exc:
                    self.tracker.valid = False
                    self.tracker.reason = 'Registration failed: '+str(exc)
                self.future, self.job = None, None
            # Deserialize only the newest packet at 2 Hz; no per-point callback work.
            if (self.future is None and self.pending is not None and self.body is not None
                    and self.tracker.seed is not None and now-self.last_schedule >= .5):
                raw, received = self.pending
                self.pending = None
                try:
                    cloud = deserialize_message(raw, PointCloud2)
                    source_stamp = self.seconds(cloud.header.stamp)
                    if cloud.header.frame_id != WORLD_FRAME or not -.10 <= ros_now-source_stamp <= timing.map_cloud:
                        raise ValueError('Current scan is stale or has an unexpected frame')
                    if not -.10 <= ros_now-self.body_stamp <= timing.odom:
                        raise ValueError('Current body odometry is stale')
                    points = decode_cloud(cloud)
                    guess = self.tracker.matrix if self.tracker.matrix is not None else self.tracker.seed
                    self.job = (self.tracker.generation, self.tracker.session, now, self.body.copy())
                    self.future = self.worker.submit(self.matcher.align, points, guess.copy(), self.body.copy(),
                        tracking=self.tracker.matrix is not None)
                    self.last_schedule = now
                except (ValueError, TypeError) as exc:
                    self.tracker.valid = False
                    self.tracker.reason = str(exc)
            live = self.live_valid and now-self.live_valid_rx < .5
            cloud_age, odom_age = ros_now-self.cloud_stamp, ros_now-self.body_stamp
            valid = self.tracker.current(now, cloud_age=cloud_age, odom_age=odom_age, live_valid=live,
                                         odom_timeout=timing.odom, cloud_timeout=timing.map_cloud)
            self.valid_pub.publish(Bool(data=valid))
            feedback = operator_feedback(self.tracker, self.seed_receipt, now,
                valid=valid, body_present=self.body is not None, live_valid=live,
                cloud_age=cloud_age, odom_age=odom_age,
                registration_running=self.future is not None, last_match=self.latest_match,
                initial_pose_mode=options.initial_pose_mode, initial_pose_source=self.initial_pose_source,
                odom_timeout=timing.odom, cloud_timeout=timing.map_cloud)
            match = self.latest_match
            def finite(value):
                return float(value) if value is not None and math.isfinite(value) else None
            self.status_pub.publish(String(data=json.dumps({
                'valid': valid, **feedback, 'map_id': archive.map_id,
                'session_id': self.tracker.session, 'locked': self.tracker.locked,
                # Same-message transform and validity for read-only teaching;
                # separate ROS status/TF topics need not arrive in lockstep.
                'map_from_world': self.tracker.matrix.tolist() if self.tracker.matrix is not None else None,
                'alignment_generation': self.tracker.generation, 'seed_floor': self.selected_floor,
                'generation': self.tracker.generation,
                'cloud_age_sec': finite(cloud_age), 'odom_age_sec': finite(odom_age),
                'odom_timeout_sec': timing.odom, 'cloud_timeout_sec': timing.map_cloud,
                'registration_age_sec': finite(now-self.tracker.accepted_at),
                'method': 'seeded full-SE3 trimmed ICP',
                'calibration_verified': True,
                'fitness': finite(match.fitness) if match else None,
                'rmse_m': finite(match.rmse) if match else None,
                'condition_ratio': finite(match.condition_ratio) if match else None,
                'position_std_m': finite(match.position_std_m) if match else None,
                'rotation_std_rad': finite(match.rotation_std_rad) if match else None,
                'source_count': int(match.source_count) if match else None,
                'target_count': int(match.target_count) if match else None,
                'map_index_count': int(match.map_index_count) if match else None,
                'target_search': 'full_voxel_index_local_radius',
                'correspondences': int(match.correspondences) if match else None,
                'correction_m': finite(match.correction_m) if match else None,
                'correction_deg': finite(math.degrees(match.correction_rad)) if match else None,
            }, allow_nan=False)))
            if self.tracker.matrix is not None:
                value = self.tracker.matrix
                message = TransformStamped()
                message.header.frame_id, message.child_frame_id = MAP_FRAME, WORLD_FRAME
                message.header.stamp = self.get_clock().now().to_msg()
                p, q = message.transform.translation, message.transform.rotation
                p.x, p.y, p.z = map(float, value[:3, 3])
                q.x, q.y, q.z, q.w = map(float, matrix_quaternion(value[:3, :3]))
                self.alignment_pub.publish(message)
                # The alignment is constant while a prepared mission exists.
                # A zero-stamp visual link also precedes old saved-map objects.
                message.header.stamp.sec = message.header.stamp.nanosec = 0
                self.tf_pub.publish(TFMessage(transforms=[message]))

    node = Localizer()
    spin_and_cleanup_localizer(node, rclpy, Bool(data=False))


if __name__ == '__main__':
    main()
