"""Ordered continuous survey following and live body collision checks; no ROS."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


@dataclass(frozen=True)
class FollowResult:
    command: tuple
    ready: bool
    reason: str
    progress_m: float
    total_m: float
    completed: bool = False


class ObstacleCloud:
    """All finite points near the measured body; no random point dropping.

    The generous crop contains every possible probe used before this snapshot
    expires. A point-count limit rejects work instead of dropping obstacles.
    """
    def __init__(self, points, body_position):
        points = np.asarray(points, dtype=float)
        body = np.asarray(body_position, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or not 0 < len(points) <= 500000
                or body.shape != (3,) or not np.isfinite(body).all()):
            raise ValueError('点云大小或参考机身位姿无效')
        finite = np.isfinite(points).all(axis=1)
        if not finite.any():
            raise ValueError('点云没有有效坐标')
        points = points[finite]
        points = points[(np.abs(points-body) <= [3., 3., 3.]).all(axis=1)]
        self.origin = body.copy()
        self.points = np.ascontiguousarray(points)
        self.tree = cKDTree(points[:, :2]) if len(points) else None

    def clear(self, probes, radius, body_height, ground_path=None):
        probes = np.asarray(probes, dtype=float)
        if (probes.ndim != 2 or probes.shape[1] != 3 or not np.isfinite(probes).all()
                or np.any(np.abs(probes-self.origin) > [2., 2., 2.])):
            return False
        if self.tree is None:
            return True
        neighborhoods = self.tree.query_ball_point(probes[:, :2], radius, workers=1)
        terrain = set()
        if ground_path is not None:
            ground_path = np.asarray(ground_path, dtype=float)
            if ground_path.ndim != 2 or ground_path.shape[1] != 3 or len(ground_path) < 2 or not np.isfinite(ground_path).all():
                return False
            ids = np.unique(np.concatenate([np.asarray(group, dtype=int) for group in neighborhoods]))
            points = self.points[ids]
            nearest, body_z = np.full(len(ids), math.inf), np.full(len(ids), math.inf)
            for first, last in zip(ground_path, ground_path[1:]):
                delta = last-first
                square = float(np.dot(delta[:2], delta[:2]))
                fraction = np.clip((points[:, :2]-first[:2]) @ delta[:2]/max(square, 1e-12), 0., 1.)
                if square < 1e-10:
                    fraction[:] = float(last[2] < first[2])
                projected = first+fraction[:, None]*delta
                distance = np.sum((points[:, :2]-projected[:, :2])**2, axis=1)
                closer = distance < nearest-1e-9
                tied = np.abs(distance-nearest) <= 1e-9
                body_z = np.where(closer, projected[:, 2], np.where(tied, np.minimum(body_z, projected[:, 2]), body_z))
                nearest = np.minimum(nearest, distance)
            # The local *ordered* route supplies terrain height along a stair.
            # Equal-XY branches use the lower height, never a higher floor that
            # could erase an obstacle. This is exclusion, not support evidence.
            terrain = set(ids[points[:, 2] <= body_z-body_height+.14+1e-6].tolist())
        for point, ids in zip(probes, neighborhoods):
            if terrain:
                ids = [index for index in ids if index not in terrain]
            heights = self.points[ids, 2]
            # Only the body envelope is checked. Ground exclusion uses the
            # actual configured standing clearance, not a flat floor or Z=0.
            if np.any((heights > point[2]-body_height+.14) & (heights < point[2]+.27)):
                return False
        return True


class SurveyFollower:
    """No intermediate arrivals/dwell; advance only within a local 3-D arc window."""
    def __init__(self, points, *, max_speed=.2, max_yaw=.35, body_height=.4,
                 physical_radius=.22, obstacle_margin=.02, corridor=.2):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 20000 or not np.isfinite(points).all():
            raise ValueError('回放需要有限的三维实测轨迹')
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) >= .001]
        points = points[keep]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if len(points) < 2 or np.any(lengths > .60):
            raise ValueError('实测轨迹存在超过 0.60 米的中断，不能自动跨越')
        if (not all(math.isfinite(v) for v in (max_speed, max_yaw, body_height, physical_radius, obstacle_margin, corridor))
                or not 0 < max_speed <= .5 or not 0 < max_yaw <= .8
                or not .15 <= body_height <= .7 or not .15 <= physical_radius <= .4
                or not 0 <= obstacle_margin <= .1 or not .05 <= corridor <= .4):
            raise ValueError('回放速度、足迹或走廊参数无效')
        self.points, self.lengths = points.copy(), lengths
        self.arc = np.r_[0., np.cumsum(lengths)]
        self.total = float(self.arc[-1])
        self.max_speed, self.max_yaw, self.body_height = max_speed, max_yaw, body_height
        self.radius, self.corridor = physical_radius+obstacle_margin, corridor
        self.progress, self.speed, self.last_time = 0., 0., None
        self.started, self.fault = False, None
        self.diagnostics = {}

    def point(self, arc):
        arc = float(np.clip(arc, 0., self.total))
        index = min(int(np.searchsorted(self.arc, arc, side='right')-1), len(self.lengths)-1)
        fraction = (arc-self.arc[index])/self.lengths[index]
        return self.points[index]+fraction*(self.points[index+1]-self.points[index])

    def result(self, ready, reason, command=(0., 0., 0.), completed=False):
        return FollowResult(tuple(float(v) for v in command), bool(ready), str(reason),
                            float(self.progress), self.total, bool(completed))

    def fail(self, reason, enabled):
        self.speed = 0.
        if enabled or self.started:
            self.fault = str(reason)
        return self.result(False, reason)

    def tick(self, now, position, yaw, obstacles, *, enabled, healthy=True, reason='定位或点云已过期'):
        position = np.asarray(position, dtype=float)
        if self.fault is not None:
            return self.result(False, self.fault)
        if (not healthy or obstacles is None or position.shape != (3,) or not np.isfinite(position).all()
                or not math.isfinite(yaw) or not math.isfinite(now)):
            return self.fail(reason, enabled)
        dt = .05 if self.last_time is None else now-self.last_time
        self.last_time = now
        if dt <= 0. or dt > .25:
            return self.fail('回放控制时间中断', enabled)
        # A spatially close later loop/stair segment is never searched globally.
        low = max(0., self.progress-.06)
        high = min(self.total, self.progress+max(.10, self.max_speed*dt+.06))
        if not self.started:
            high = min(self.total, .20)
        start = max(0, int(np.searchsorted(self.arc, low, side='right')-1))
        end = min(len(self.lengths), int(np.searchsorted(self.arc, high, side='right')))
        candidates = []
        for index in range(start, end):
            first, delta = self.points[index], self.points[index+1]-self.points[index]
            fraction = float(np.clip(np.dot(position-first, delta)/(self.lengths[index]**2), 0., 1.))
            arc = float(np.clip(self.arc[index]+fraction*self.lengths[index], low, high))
            projected = self.point(arc)
            candidates.append((float(np.linalg.norm(position-projected)), arc))
        distance, proposed = min(candidates)
        if distance > self.corridor:
            return self.fail('机器狗离开当前有序实测轨迹走廊，不能跳到后续交叉路线', enabled)
        if enabled:
            self.started = True
            self.progress = max(self.progress, proposed)
        remaining = self.total-self.progress
        completed = remaining <= .08 and np.linalg.norm(position-self.points[-1]) <= .08
        lookahead = min(self.total, self.progress+.30)
        target = self.point(lookahead)
        direction = target[:2]-position[:2]
        error = angle(math.atan2(direction[1], direction[0])-yaw) if np.linalg.norm(direction) > .005 else 0.
        self.diagnostics = dict(position=position.tolist(), yaw_rad=float(yaw),
                                target=target.tolist(), heading_error_rad=float(error),
                                route_distance_m=float(distance), max_speed_mps=self.max_speed)
        if not completed and abs(error) > 2.8:
            return self.fail('实测路线需要接近 180 度原地掉头，请先调整起始朝向或路线', enabled)
        wanted_speed = min(self.max_speed, math.sqrt(max(0., 2*.3*remaining)))
        wanted_speed *= max(0., math.cos(error))**2
        if abs(error) > .6 or completed or not enabled:
            wanted_speed = 0.
        self.speed = min(wanted_speed, self.speed+.3*dt)
        yaw_rate = float(np.clip(error, -self.max_yaw, self.max_yaw)) if not completed else 0.
        # Check the upcoming recorded route AND the actual commanded short
        # motion. The two offset cylinders match SCAN's 0.18 m body offsets.
        horizon = min(self.total, self.progress+max(.45, self.speed*.5+self.speed**2/(2*.3)+.1))
        route_arcs = np.linspace(self.progress, horizon, max(2, int(math.ceil((horizon-self.progress)/.04))+1))
        probes = [position.copy()]
        for arc in route_arcs:
            p = self.point(arc)
            tangent = self.point(min(self.total, arc+.03))-self.point(max(0., arc-.03))
            heading = tangent[:2]/np.linalg.norm(tangent[:2]) if np.linalg.norm(tangent[:2]) > .001 else np.array([math.cos(yaw), math.sin(yaw)])
            for offset in (-.18, 0., .18):
                probes.append(p+np.r_[offset*heading, 0.])
        for duration in np.linspace(0., .8, 9):
            if abs(yaw_rate) > .001:
                displacement = self.speed/yaw_rate*np.array([math.sin(yaw+yaw_rate*duration)-math.sin(yaw),
                                                             math.cos(yaw)-math.cos(yaw+yaw_rate*duration)])
            else:
                displacement = self.speed*duration*np.array([math.cos(yaw), math.sin(yaw)])
            predicted = position+np.r_[displacement, 0.]
            predicted[2] = self.point(min(self.total, self.progress+self.speed*duration))[2]
            tangent = np.array([math.cos(yaw+yaw_rate*duration), math.sin(yaw+yaw_rate*duration)])
            for offset in (-.18, 0., .18):
                probes.append(predicted+np.r_[offset*tangent, 0.])
        ground_start, ground_end = max(0., self.progress-.15), min(self.total, horizon+.45)
        ground_arcs = np.unique(np.r_[np.linspace(ground_start, ground_end,
            max(2, int(math.ceil((ground_end-ground_start)/.04))+1)),
            self.arc[(self.arc >= ground_start) & (self.arc <= ground_end)]])
        ground_path = np.asarray([self.point(arc) for arc in ground_arcs])
        if not obstacles.clear(probes, self.radius, self.body_height, ground_path):
            return self.fail('前方实测路线或机身扫掠范围出现障碍；已停止，请检查后重新开始', enabled)
        if not enabled:
            self.speed = 0.
            return self.result(True, '实测轨迹回放已就绪，等待明确启用运动')
        if completed:
            return self.result(True, '已到实测轨迹终点', completed=True)
        reason = '原地调整朝向，前进速度为零' if abs(error) > .6 else '正在连续跟随实测轨迹'
        return self.result(True, reason, (self.speed, 0., yaw_rate))
