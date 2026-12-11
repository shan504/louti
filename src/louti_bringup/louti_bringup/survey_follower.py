"""Ordered continuous survey following and live body collision checks; no ROS."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .stair_landing import StairLandingGuide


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
    def __init__(self, points, body_position, snapshot_id=None):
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
        self.spatial_tree = None
        self.cluster_sizes = {}
        self.snapshot_id = snapshot_id
        self.last_check = {}

    def cluster_size(self, index):
        """6 cm connected component size, capped at nine (not a radius count).

        Searching at most nine neighbors per vertex bounds the work. A long
        thin object remains a large component even if each point has few
        immediate neighbors. Cached sizes belong only to this immutable scan.
        """
        index = int(index)
        if index in self.cluster_sizes:
            return self.cluster_sizes[index]
        if self.spatial_tree is None:
            self.spatial_tree = cKDTree(self.points)
        seen, pending = {index}, [index]
        while pending and len(seen) <= 8:
            current = pending.pop()
            if self.cluster_sizes.get(current, 0) >= 9:
                for item in seen:
                    self.cluster_sizes[item] = 9
                return 9
            distance, neighbors = self.spatial_tree.query(self.points[current], k=9,
                distance_upper_bound=.060000001, workers=1)
            for neighbor in neighbors[np.isfinite(distance)]:
                neighbor = int(neighbor)
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        size = min(9, len(seen))
        for item in seen:
            self.cluster_sizes[item] = size
        return size

    def ground_boundary_support(self, anchors, candidates):
        """Filter millimetric boundary noise only with surrounding plane evidence.

        Anchors already passed the ordered-route terrain test. Newly accepted
        points never become anchors, so this cannot grow a free-space region.
        Bound the work; candidates beyond the budget remain collision points.
        """
        if len(anchors) < 8 or not len(candidates):
            return set()
        support = self.points[anchors]
        tree = cKDTree(support[:, :2])
        candidates = candidates[:128]
        distance, neighbors = tree.query(self.points[candidates, :2], k=32,
                                         distance_upper_bound=.18, workers=1)
        accepted = set()
        for index, distances, indices in zip(candidates, distance, neighbors):
            point = self.points[index]
            local = support[indices[np.isfinite(distances)]]-point
            local = np.unique(local[np.abs(local[:, 2]) <= .06], axis=0)
            if len(local) < 8 or np.any(np.ptp(local[:, :2], axis=0) < .10):
                continue
            # No extrapolation across a stair edge or from one side of a wall.
            if not all(np.any((local[:, 0]*x > .015) & (local[:, 1]*y > .015))
                       for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1))):
                continue
            design = np.column_stack((local[:, :2], np.ones(len(local))))
            plane, _, rank, _ = np.linalg.lstsq(design, local[:, 2], rcond=None)
            if (rank == 3 and np.linalg.norm(plane[:2]) <= math.tan(math.radians(15.))
                    and np.max(np.abs(design @ plane-local[:, 2])) <= .008
                    and abs(plane[2]) <= .010):
                accepted.add(int(index))
        return accepted

    def clear(self, probes, radius, body_height, ground_path=None):
        self.last_check = {'kind': 'clear', 'ground_boundary_filtered': 0}
        probes = np.asarray(probes, dtype=float)
        if (probes.ndim != 2 or probes.shape[1] != 3 or not np.isfinite(probes).all()
                or np.any(np.abs(probes-self.origin) > [2., 2., 2.])):
            self.last_check = {'kind': 'invalid_probe'}
            return False
        if self.tree is None:
            return True
        neighborhoods = self.tree.query_ball_point(probes[:, :2], radius, workers=1)
        terrain = set()
        route_distance = {}
        boundary_filtered = set()
        if ground_path is not None:
            ground_path = np.asarray(ground_path, dtype=float)
            if ground_path.ndim != 2 or ground_path.shape[1] != 3 or len(ground_path) < 2 or not np.isfinite(ground_path).all():
                self.last_check = {'kind': 'invalid_ground_path'}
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
            ceiling = body_z-body_height+.14
            below = points[:, 2] <= ceiling+1e-6
            terrain = set(ids[below].tolist())
            boundary = ids[(~below) & (points[:, 2] <= ceiling+.02)]
            boundary_filtered = self.ground_boundary_support(ids[below], boundary)
            terrain.update(boundary_filtered)
            self.last_check['ground_boundary_filtered'] = len(boundary_filtered)
            route_distance = dict(zip(ids.tolist(), np.sqrt(nearest).tolist()))
        for point, ids in zip(probes, neighborhoods):
            if terrain:
                ids = [index for index in ids if index not in terrain]
            heights = self.points[ids, 2]
            # Only the body envelope is checked. Ground exclusion uses the
            # actual configured standing clearance, not a flat floor or Z=0.
            hit = np.asarray(ids, dtype=int)[(heights > point[2]-body_height+.14) & (heights < point[2]+.27)]
            if len(hit):
                # Up to eight connected points label a possible speckle. Even
                # one hit stops forward output until another clear scan.
                sizes = np.array([self.cluster_size(i) for i in hit])
                distances = np.array([route_distance.get(int(i), math.inf) for i in hit])
                order = np.argsort(np.linalg.norm(self.points[hit]-self.origin, axis=1))[:16]
                self.last_check = dict(kind='collision', hit_count=int(len(hit)),
                    points_world=self.points[hit[order]].tolist(), probe_world=point.tolist(),
                    envelope_z=[float(point[2]-body_height+.14), float(point[2]+.27)],
                    cluster_sizes_capped_at_9=sizes[order].tolist(),
                    noise_cluster_max_points=8, cluster_link_m=.06,
                    sparse_in_route_band=bool(np.all(sizes <= 8) and np.all(distances <= .30)),
                    radius_m=float(radius), terrain_points_excluded=int(len(terrain)),
                    ground_boundary_filtered=len(boundary_filtered))
                return False
        return True


class SurveyFollower:
    """No intermediate arrivals/dwell; advance only within a local 3-D arc window."""
    def __init__(self, points, *, max_speed=.2, max_yaw=.35, body_height=.4,
                 physical_radius=.22, obstacle_margin=.02, corridor=.2,
                 collision_check_enabled=True):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 20000 or not np.isfinite(points).all():
            raise ValueError('回放需要有限的三维实测轨迹')
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) >= .001]
        points = points[keep]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if len(points) < 2 or np.any(lengths > .60):
            raise ValueError('实测轨迹存在超过 0.60 米的中断，不能自动跨越')
        if (not all(math.isfinite(v) for v in (max_speed, max_yaw, body_height, physical_radius, obstacle_margin, corridor))
                or type(collision_check_enabled) is not bool
                or not 0 < max_speed <= .5 or not 0 < max_yaw <= .8
                or not .15 <= body_height <= .7 or not .15 <= physical_radius <= .4
                or not 0 <= obstacle_margin <= .1 or not .05 <= corridor <= .4):
            raise ValueError('回放速度、足迹或走廊参数无效')
        self.points, self.lengths = points.copy(), lengths
        self.arc = np.r_[0., np.cumsum(lengths)]
        self.total = float(self.arc[-1])
        self.stair_guide = StairLandingGuide(self.points, self.arc)
        self.max_speed, self.max_yaw, self.body_height = max_speed, max_yaw, body_height
        self.radius, self.corridor = physical_radius+obstacle_margin, corridor
        self.collision_check_enabled = collision_check_enabled
        self.progress, self.speed, self.last_time = 0., 0., None
        self.started, self.fault = False, None
        self.diagnostics = {}
        self.pending_obstacle = None
        self.transient_clouds_filtered = 0

    def obstacle_result(self, now, position, yaw, obstacles, clear, enabled):
        """Hold zero for a sparse first hit; only a fresh clear scan releases it.

        Dense hits or a repeat in another scan latch a stop immediately. No
        points are cleared merely because they fall near the recorded route.
        """
        token = obstacles.snapshot_id if obstacles.snapshot_id is not None else obstacles
        pending = self.pending_obstacle
        if clear:
            if pending is None:
                return None
            if now-pending['since'] >= .60:
                return self.fail('孤立点确认超时，没有及时完成更新点云检查', enabled)
            if token != pending['token']:
                self.transient_clouds_filtered += 1
                self.diagnostics['transient_clouds_filtered'] = self.transient_clouds_filtered
                self.pending_obstacle = None
                return None
            self.speed = 0.
            return self.result(True, '疑似孤立飘点：暂缓前进，等待下一帧确认')
        detail = dict(obstacles.last_check)
        if detail.get('kind') != 'collision':
            return self.fail('实时点云碰撞检查范围无效', enabled)
        samples = np.asarray(detail['points_world'])-position
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.column_stack((c*samples[:, 0]+s*samples[:, 1],
                                  -s*samples[:, 0]+c*samples[:, 1], samples[:, 2]))
        detail['points_relative_forward_left_up'] = local.tolist()
        self.diagnostics['obstacle'] = detail
        self.diagnostics['transient_clouds_filtered'] = self.transient_clouds_filtered
        first = local[0]
        location = (f"命中{detail['hit_count']}点；最近点 前{first[0]:+.2f}m/"
                    f"左{first[1]:+.2f}m/相对机身高{first[2]:+.2f}m")
        self.speed = 0.
        # The 0.30 m band only permits temporal denoising of isolated points.
        # A fresh scan with ANY remaining collision confirms the stop; no
        # spatial matching tolerance can erase a thin or moving obstacle.
        if (not detail['sparse_in_route_band'] or
                (pending is not None and token != pending['token']) or
                (pending is not None and now-pending['since'] >= .60)):
            return self.fail('点云障碍确认；'+location+'；已停止', enabled)
        if pending is None:
            self.pending_obstacle = {'token': token, 'since': now}
        return self.result(True, '疑似孤立飘点：暂缓前进，等待下一帧确认；'+location)

    def point(self, arc):
        arc = float(np.clip(arc, 0., self.total))
        index = min(int(np.searchsorted(self.arc, arc, side='right')-1), len(self.lengths)-1)
        fraction = (arc-self.arc[index])/self.lengths[index]
        return self.points[index]+fraction*(self.points[index+1]-self.points[index])

    def nearby_prefix(self, position, progress):
        """Consume only a contiguous, already-near short route prefix.

        A short recorded backtrack can trap the nearest projection at its first
        vertex while the 30 cm carrot lies only centimetres from the robot.
        Treat that bounded pocket as reached instead of chasing it backwards.
        Every intervening vertex must be inside the same convex 3-D ball and
        height slab; stop at the FIRST exit, never search a later branch. Keep
        the final 30 cm for the ordinary endpoint approach.
        """
        stop = min(progress+.60, self.total-.30)
        if stop <= progress:
            return progress
        radius = min(.25, self.corridor)
        arcs = np.unique(np.r_[progress,
            self.arc[(self.arc > progress) & (self.arc < stop)], stop])
        accepted = progress
        for arc in arcs:
            offset = self.point(arc)-position
            if np.linalg.norm(offset) > radius or abs(offset[2]) > .08:
                break
            accepted = float(arc)
        return accepted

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
        if self.stair_guide.active is not None:
            high = min(high, self.stair_guide.sections[self.stair_guide.active]['gate_arc_m'])
            low = min(low, high)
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
        lookahead = min(self.total, self.progress+.30)
        target = self.point(lookahead)
        recovered = 0.
        stair = self.stair_guide.select(self.progress, position, self.point, enabled)
        # Only recover a degenerate carrot, not every corner or reverse leg.
        # Preflight must not consume progress.
        if stair is None and enabled and lookahead < self.total and np.linalg.norm(target[:2]-position[:2]) < .15:
            accepted = self.nearby_prefix(position, self.progress)
            recovered = accepted-self.progress
            self.progress = accepted
            lookahead = min(self.total, self.progress+.30)
            target = self.point(lookahead)
        if stair is not None:
            target, lookahead = stair['target'], stair['target_arc']
        remaining = self.total-self.progress
        completed = remaining <= .08 and np.linalg.norm(position-self.points[-1]) <= .08
        direction = target[:2]-position[:2]
        error = angle(math.atan2(direction[1], direction[0])-yaw) if np.linalg.norm(direction) > .005 else 0.
        if stair is not None:
            error = angle(stair['heading']-yaw)
        self.diagnostics = dict(position=position.tolist(), yaw_rad=float(yaw),
                                target=target.tolist(), heading_error_rad=float(error),
                                target_distance_xy_m=float(np.linalg.norm(direction)),
                                target_arc_m=float(lookahead), nearby_prefix_accepted_m=float(recovered),
                                route_distance_m=float(distance), max_speed_mps=self.max_speed,
                                collision_check_enabled=self.collision_check_enabled,
                                transient_clouds_filtered=self.transient_clouds_filtered)
        self.diagnostics['stair_phase'] = 'ordinary' if stair is None else 'approach_landing'
        if stair is not None:
            self.diagnostics['stair_landing'] = {k: v for k, v in stair.items() if k not in ('target', 'heading')}
        # A stair landing can legitimately reverse the route heading. Turn
        # toward the ordered target at any angle without latching a fault;
        # keep translation zero until aligned, using the same yaw-rate limit.
        wanted_speed = min(self.max_speed, math.sqrt(max(0., 2*.3*remaining)))
        wanted_speed *= max(0., math.cos(error))**2
        if abs(error) > .6 or completed or not enabled or (stair is not None and stair['hold']):
            wanted_speed = 0.
        self.speed = min(wanted_speed, self.speed+.3*dt)
        yaw_rate = float(np.clip(error, -self.max_yaw, self.max_yaw)) if not completed else 0.
        if stair is not None and stair['hold']:
            yaw_rate = 0.
        if self.collision_check_enabled:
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
            clear = obstacles.clear(probes, self.radius, self.body_height, ground_path)
            obstacle_result = self.obstacle_result(now, position, yaw, obstacles, clear, enabled)
            if obstacle_result is not None:
                return obstacle_result
        if not enabled:
            self.speed = 0.
            return self.result(True, '实测轨迹回放已就绪，等待明确启用运动')
        if completed:
            return self.result(True, '已到实测轨迹终点', completed=True)
        reason = '原地调整朝向，前进速度为零' if abs(error) > .6 else '正在连续跟随实测轨迹'
        if stair is not None:
            reason = ('已到平台入口，等待机身位置与高度确认' if stair['hold'] else
                      '沿当前楼梯方向上行，到平台后再转弯')
        return self.result(True, reason, (self.speed, 0., yaw_rate))
