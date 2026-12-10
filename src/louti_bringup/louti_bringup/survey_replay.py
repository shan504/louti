"""Extract one continuous BODY route from an already saved mapping survey.

This module deliberately does not snap to floor cells or search the patrol graph.
The source order is authoritative, including stair heights, loops and return legs.
Only bounded local back-and-forth pockets are replaced by forward chords.
It prepares geometry only; live localization and motion guards remain mandatory.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SurveyReplay:
    points: np.ndarray
    final_yaw: float
    # Initial simplification vertices, before resampling/local backtrack cleanup.
    source_indices: np.ndarray
    length_m: float
    source_point_count: int
    simplification_tolerance_m: float
    small_backtracks_removed: int = 0
    length_before_cleanup_m: float = 0.


def _height_returning_pocket(section, residual, forward, incoming, outgoing):
    """A bounded retreat with height bobbing that rejoins the same stair run.

    Unlike the flat-pocket case, a real height gain must not be erased: the
    rejoin is within 6 cm of entry height and both approach and departure keep
    the same ascent/descent sign. A new flight, a lateral landing turn and a
    monotone riser do not satisfy this pattern. Distances are local to entry,
    not global X/Y signs. This is geometric cleanup, not proof of clearance.
    """
    local = section-section[0]
    lateral = local[:, :2] @ np.array([-forward[1], forward[0]])
    along = local[:, :2] @ forward
    onward = float(np.linalg.norm(outgoing[:2]))
    return bool(
        .08 <= np.ptp(section[:, 2]) <= .18
        and abs(local[-1, 2]) <= .06
        and np.min(along) >= -.22
        and np.max(np.abs(lateral)) <= .08
        and np.max(np.linalg.norm(residual, axis=1)) <= .22
        and np.max(np.abs(residual[:, 2])) <= .12
        and abs(incoming[2]) >= .005 and abs(outgoing[2]) >= .005
        and incoming[2]*outgoing[2] > 0.
        and onward >= .005
        and float(outgoing[:2] @ forward)/onward >= math.cos(math.pi/4))


def _forward_local_backtracks(points):
    """Replace a small reverse-and-rejoin pocket, never a whole return leg.

    Work on the bounded, resampled polyline so a long subsequent straight cannot
    hide the first forward rejoin. Require consistent incoming/onward direction,
    Flat pockets retain the original <=60 cm arc / 12 cm chord / 4 cm height /
    2 cm vertical-error bounds. A height-returning pocket has <=80 cm arc and
    the additional bounds in _height_returning_pocket. A normal corner, riser
    or larger detour remains; only the FIRST forward rejoin is considered.
    Accepted pockets are disjoint: do not repeatedly simplify a replacement.
    """
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    kept, removed, i = [0], 0, 1
    while i < len(points)-1:
        kept.append(i)
        incoming = points[i]-points[kept[-2]]
        norm = float(np.linalg.norm(incoming[:2]))
        chosen = None
        if norm >= .005:
            forward = incoming[:2]/norm
            if float((points[i+1, :2]-points[i, :2]) @ forward) < -1e-6:
                for j in range(i+2, len(points)):
                    local_arc = arc[j]-arc[i]
                    if local_arc > .80:
                        break
                    section = points[i:j+1]
                    height_range = np.ptp(section[:, 2])
                    if height_range > .18:
                        break
                    delta = points[j]-points[i]
                    advance = float(delta[:2] @ forward)
                    if advance < .02:
                        continue
                    # At the FIRST forward rejoin, accept or keep this pocket.
                    # Never search past an invalid rejoin for a nicer shortcut.
                    horizontal = float(np.linalg.norm(delta[:2]))
                    square = float(delta @ delta)
                    fraction = np.clip((section-points[i]) @ delta/square, 0., 1.)
                    residual = section-(points[i]+fraction[:, None]*delta)
                    flat = (local_arc <= .60 and height_range <= .04
                            and np.max(np.linalg.norm(residual, axis=1)) <= .12
                            and np.max(np.abs(residual[:, 2])) <= .02)
                    height_return = (j+1 < len(points) and _height_returning_pocket(
                        section, residual, forward, incoming, points[j+1]-points[j]))
                    if advance/horizontal >= math.cos(math.pi/4) and (flat or height_return):
                        chosen = j
                    break
        if chosen is None:
            i += 1
        else:
            kept.append(chosen)
            removed += 1
            i = chosen+1
    if kept[-1] != len(points)-1:
        kept.append(len(points)-1)
    return points[kept].copy(), removed


def _ordered_vertices(points, tolerance, max_vertices):
    """Bound chord error and retain significant backwards progress along it.

    Ordinary polyline simplification can erase a collinear out-and-back journey.
    A projection reversal therefore also splits the source, at its earlier peak.
    The iterative implementation cannot overflow Python's recursion limit.
    """
    selected = {0, len(points)-1}
    pending = [(0, len(points)-1)]
    while pending:
        first, last = pending.pop()
        if last-first < 2:
            continue
        section = points[first:last+1]
        delta = section[-1]-section[0]
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            distances = np.linalg.norm(section-section[0], axis=1)
            split = int(np.argmax(distances))
            error = float(distances[split])
        else:
            progress = (section-section[0]) @ (delta/length)
            projected = section[0]+np.clip(progress, 0., length)[:, None]*(delta/length)
            distances = np.linalg.norm(section-projected, axis=1)
            split = int(np.argmax(distances))
            error = float(distances[split])
            reversal = np.maximum.accumulate(progress)-progress
            trough = int(np.argmax(reversal))
            if reversal[trough] > tolerance and reversal[trough] > error:
                peak = int(np.argmax(progress[:trough+1]))
                if 0 < peak < len(section)-1:
                    split, error = peak, float(reversal[trough])
        if error <= tolerance:
            continue
        if not 0 < split < last-first:
            raise ValueError('保存轨迹无法在有界误差内简化，未生成跨段连接')
        middle = first+split
        selected.add(middle)
        if len(selected) > max_vertices:
            raise ValueError('保存轨迹转折过多，超过单次连续回放点数上限')
        pending.extend(((first, middle), (middle, last)))
    return np.asarray(sorted(selected), dtype=np.int64)


def extract_survey_replay(map_object, *, spacing=.15, jitter_tolerance=.02,
                          max_source_gap=.35, max_points=10000):
    """Return an ordered, bounded 3-D replay of the saved BODY trajectory.

    Consecutive raw source gaps are checked *before* simplification. Every
    initially retained chord stays within ``jitter_tolerance`` of its source
    section. Local backtrack cleanup has separate bounds documented above;
    larger return legs remain in order. The first and final
    points are the exact saved source positions. Final yaw is the recorded last
    BODY orientation, not a guessed direction of the last segment.
    """
    if (not np.isfinite([spacing, jitter_tolerance, max_source_gap]).all()
            or not .03 <= spacing <= .30 or not .001 <= jitter_tolerance <= .03
            or not .05 <= max_source_gap <= .50
            or isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer))
            or not 2 <= max_points <= 10000):
        raise ValueError('无效的保存轨迹回放采样参数')
    try:
        points = np.asarray(map_object.trajectory, dtype=float)
        quaternions = np.asarray(map_object.trajectory_quaternions, dtype=float)
        saved_start = np.asarray(map_object.metadata['start_body_pose']['position'], dtype=float)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError('地图缺少原始 BODY 轨迹或保存起点，不能生成回放路线') from exc
    if (points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 3000000
            or quaternions.shape != (len(points), 4) or saved_start.shape != (3,)
            or not np.isfinite(points).all() or not np.isfinite(quaternions).all()
            or not np.isfinite(saved_start).all()):
        raise ValueError('保存的 BODY 轨迹或姿态数据无效')
    if not np.allclose(saved_start, points[0], atol=1e-6, rtol=0.):
        raise ValueError('保存起点与原始 BODY 轨迹不一致，不能额外连接起点')
    quaternion_norms = np.linalg.norm(quaternions, axis=1)
    if np.any(np.abs(quaternion_norms-1.) > .01):
        raise ValueError('保存的 BODY 姿态四元数无效')
    source_steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    invalid = np.flatnonzero(source_steps > max_source_gap)
    if len(invalid):
        index = int(invalid[0])
        raise ValueError(f'原始建图轨迹第 {index}→{index+1} 帧跳变 '
                         f'{source_steps[index]:.3f} 米，不能补线跨过定位断点')
    # Copy because the loaded map and its exact saved start must remain immutable.
    source = points.copy()
    source[0] = saved_start
    vertices = _ordered_vertices(source, jitter_tolerance, max_points)
    polyline = source[vertices]
    lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    length = float(np.sum(lengths))
    if (length < .15 or np.max(np.linalg.norm(source-source[0], axis=1)) < .08
            or np.any(lengths < .001)):
        raise ValueError('保存轨迹只有原地抖动或有效行程不足，不能启动连续回放')
    subdivisions = np.maximum(1, np.ceil(lengths/spacing).astype(np.int64))
    if 1+int(subdivisions.sum()) > max_points:
        raise ValueError('保存轨迹超过单次连续回放点数上限，未截断路线或忽略终点')
    result = [polyline[0].copy()]
    for first, last, count in zip(polyline[:-1], polyline[1:], subdivisions):
        result.extend(first+(last-first)*(number/int(count)) for number in range(1, int(count)+1))
    result, backtracks_removed = _forward_local_backtracks(np.asarray(result))
    if backtracks_removed:
        # A replacement can be longer than the requested spacing. Subdivide
        # it again, retaining all surviving corners and exact endpoints. Avoid
        # duplicating unchanged samples because of floating-point roundoff.
        cleaned = [result[0].copy()]
        for first, last in zip(result[:-1], result[1:]):
            count = max(1, int(math.ceil(float(np.linalg.norm(last-first))/spacing-1e-10)))
            cleaned.extend(first+(last-first)*(number/count) for number in range(1, count+1))
        result = np.asarray(cleaned)
    if len(result) > max_points:
        raise ValueError('短折返整理后路线超过采样点数上限，未截断路线')
    result[0], result[-1] = saved_start, source[-1]
    qx, qy, qz, qw = quaternions[-1]/quaternion_norms[-1]
    final_yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
    cleaned_length = float(np.linalg.norm(np.diff(result, axis=0), axis=1).sum())
    return SurveyReplay(result, float(final_yaw), vertices, cleaned_length, len(source),
                        float(jitter_tolerance), backtracks_removed, length)
