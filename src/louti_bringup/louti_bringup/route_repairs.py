"""An operator-reviewed edit to one named route, after baseline extraction.

No global cleanup or controller policy lives here. Arc positions and the shape
below come from the operator's 2026-12-10 stairs_v3 trace. A rigid shape check
allows map/world frame differences without inventing coordinates or selecting
a different pocket. Saved raw route files are never written by this module.
"""
from dataclasses import replace
import math

import numpy as np


ROUTE_NAME = 'stairs_v3'
BASELINE_LENGTH_M = 40.85226750253317
PATCH_START_M, PATCH_END_M = 21.957, 22.576
PATCH_LABEL = 'stairs_v3 指定段修正：9855c21 基线的 21.957～22.576 米；区间外坐标不变'

# Reported coordinates are in the recorded execution frame, rounded to 4 dp.
# The approach and departure points are checked but NOT edited.
REFERENCE_ARCS = np.array([21.864, 21.957, 22.037, 22.102, 22.184,
                           22.256, 22.349, 22.452, 22.576, 22.701])
REFERENCE_POINTS = np.array([
    [.7360, 12.8001, 1.3859], [.7297, 12.8698, 1.4469],
    [.7602, 12.8158, 1.4964], [.7520, 12.7506, 1.4975],
    [.7398, 12.6923, 1.4414], [.7363, 12.6826, 1.3706],
    [.7386, 12.7692, 1.3367], [.7511, 12.8687, 1.3603],
    [.7764, 12.9750, 1.4200], [.8017, 13.0812, 1.4796]])


def apply_reviewed_route_repair(replay, route_name):
    if route_name != ROUTE_NAME:
        return replay
    points = np.asarray(replay.points)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]

    def reject(detail):
        raise ValueError('stairs_v3 指定段与已核对记录不一致：'+detail+
                         '；未修改路线，也未搜索其他路段代替。请保留原文件核对。')

    # This is deliberately tied to the reviewed recording, not every future
    # recording given the same name. Do not silently run a mismatching repair.
    if abs(float(arc[-1])-BASELINE_LENGTH_M) > .01:
        reject(f'9855c21 基线长度应为 {BASELINE_LENGTH_M:.3f} m，实际 {arc[-1]:.3f} m')
    first = int(np.argmin(np.abs(arc-PATCH_START_M)))
    last = int(np.argmin(np.abs(arc-PATCH_END_M)))
    if (last-first < 3 or first == 0 or last >= len(points)-1
            or abs(arc[first]-PATCH_START_M) > .005
            or abs(arc[last]-PATCH_END_M) > .005):
        reject('指定的两个边界顶点未找到')
    sampled = np.column_stack([np.interp(REFERENCE_ARCS, arc, points[:, axis])
                               for axis in range(3)])
    source = REFERENCE_POINTS-REFERENCE_POINTS.mean(axis=0)
    target = sampled-sampled.mean(axis=0)
    u, _, vt = np.linalg.svd(source.T @ target)
    signs = np.diag([1., 1., float(np.linalg.det(u @ vt))])
    rotation = u @ signs @ vt
    error = float(np.max(np.linalg.norm(source @ rotation-target, axis=1)))
    if error > .01:
        reject(f'局部形状误差 {error:.3f} m 超过 0.010 m')
    # Replace ONLY this reviewed pocket. Every sample before/after and the
    # exact two endpoint coordinates remain bit-for-bit identical.
    count = max(1, int(math.ceil(float(np.linalg.norm(points[last]-points[first]))/.15)))
    interior = np.asarray([points[first]+(points[last]-points[first])*(i/count)
                           for i in range(1, count)]).reshape((-1, 3))
    repaired = np.vstack((points[:first+1], interior, points[last:]))
    length = float(np.linalg.norm(np.diff(repaired, axis=0), axis=1).sum())
    return replace(replay, points=repaired, length_m=length,
                   small_backtracks_removed=replay.small_backtracks_removed+1)
