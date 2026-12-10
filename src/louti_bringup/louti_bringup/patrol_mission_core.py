"""Pure multi-floor mission state. It never calls ROS or sends a robot command."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np


ACTIVE = frozenset(('preparing', 'ready', 'running', 'aligning'))


class CommandFeedback:
    """Acknowledgements survive periodic status and unrelated successful actions."""
    def __init__(self):
        self.sequence = 0
        self.last = None
        self.errors = {}

    @staticmethod
    def group(command):
        command = command.split(':', 1)[0]
        if command in ('start', 'resume', 'pause', 'cancel'):
            return 'motion'
        if command in ('goal', 'clear', 'undo', 'load'):
            return 'queue'
        return command

    def record(self, command, accepted, message, **details):
        self.sequence += 1
        self.last = dict(seq=self.sequence, command=str(command), accepted=bool(accepted),
                         message=str(message), **details)
        group = self.group(command)
        if accepted:
            self.errors.pop(group, None)
        else:
            self.errors[group] = dict(seq=self.sequence, message=str(message))
        return dict(self.last)

    @property
    def error(self):
        return max(self.errors.values(), key=lambda value: value['seq'])['message'] if self.errors else ''

    def status(self):
        return dict(last_command=self.last, feedback_seq=self.sequence,
                    operator_feedback=self.last['message'] if self.last else '',
                    operator_errors={key: value['message'] for key, value in self.errors.items()},
                    operator_error=self.error, last_operator_error=self.error)


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def finite_vector(value, size):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f'Expected {size} finite numbers')
    return out


def rigid(value):
    out = np.asarray(value, dtype=float)
    if (out.shape != (4, 4) or not np.isfinite(out).all()
            or not np.allclose(out[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(out[:3, :3].T @ out[:3, :3], np.eye(3), atol=1e-5)
            or abs(np.linalg.det(out[:3, :3]) - 1.) > 1e-5):
        raise ValueError('Expected a finite rigid map-from-world transform')
    return out.copy()


def path_distance(position, path):
    position = finite_vector(position, 3)
    path = np.asarray(path, dtype=float)
    if len(path) == 1:
        return float(np.linalg.norm(position - path[0]))
    start, delta = path[:-1], np.diff(path, axis=0)
    t = np.clip(np.sum((position-start)*delta, axis=1) /
                np.maximum(np.sum(delta*delta, axis=1), 1e-12), 0., 1.)
    return float(np.min(np.linalg.norm(position-(start+t[:, None]*delta), axis=1)))


@dataclass(frozen=True)
class Goal:
    floor_id: str
    position: tuple
    yaw: float

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or not isinstance(value.get('floor_id'), str):
            raise ValueError('Goal needs a floor_id')
        position = finite_vector(value.get('position'), 3)
        yaw = value.get('yaw')
        if isinstance(yaw, bool) or not isinstance(yaw, (float, int)) or not math.isfinite(yaw):
            raise ValueError('Goal yaw must be finite')
        return cls(value['floor_id'], tuple(map(float, position)), angle(float(yaw)))

    def as_dict(self):
        return {'floor_id': self.floor_id, 'position': list(self.position), 'yaw': self.yaw}


class Mission:
    def __init__(self, map_id, *, corridor=.20, position_tolerance=.12,
                 yaw_tolerance=.10, max_yaw=.35, dwell=.6, continuous=False):
        if not isinstance(map_id, str) or not map_id:
            raise ValueError('A persistent map identity is required')
        if not (.05 <= corridor <= .4 and .03 <= position_tolerance <= corridor
                and .02 <= yaw_tolerance <= .3 and 0 < max_yaw <= .8 and .2 <= dwell <= 3.):
            raise ValueError('Invalid patrol tolerances')
        self.map_id = map_id
        if type(continuous) is not bool:
            raise ValueError('continuous must be a boolean')
        self.continuous = continuous
        self.corridor, self.position_tolerance = corridor, position_tolerance
        self.yaw_tolerance, self.max_yaw, self.dwell = yaw_tolerance, max_yaw, dwell
        self.goals = []
        self.index = 0
        self.phase, self.reason = 'idle', '请选择楼层并添加目标'
        self.session = None
        self.alignment = None
        self.path = None
        self.world_goals = []
        self.reached_since = None
        self.goal_indices = []
        self.progress = 0.

    @property
    def active(self):
        return self.phase in ACTIVE

    def add(self, map_id, goal):
        if self.active:
            raise ValueError('巡检运行时不能修改队列，请先暂停')
        if map_id != self.map_id:
            raise ValueError('目标属于另一张地图')
        if len(self.goals) >= 64:
            raise ValueError('单次队列最多 64 个目标')
        self.goals.append(Goal.parse(goal))
        self.phase, self.reason = 'idle', f'已添加 {len(self.goals)} 个目标，尚未启动运动'

    def clear(self):
        if self.active:
            raise ValueError('请先取消或暂停任务')
        self.goals, self.index = [], 0
        self.path, self.alignment = None, None
        self.phase, self.reason = 'idle', '队列已清空'

    def undo(self):
        if self.active:
            raise ValueError('请先暂停任务')
        if self.goals:
            self.goals.pop()
        self.index = min(self.index, len(self.goals))

    def begin(self, session, alignment, path_world, *, resume=False, goal_indices=None):
        if self.active:
            raise ValueError('已有巡检运行，请先暂停')
        if not self.goals:
            raise ValueError('请先添加目标')
        if self.continuous and (len(self.goals) != 1 or resume):
            raise ValueError('连续轨迹仅允许一个最终终点；中途恢复需要保存有序进度，当前请回起点重新开始')
        index = self.index if resume else 0
        if index >= len(self.goals):
            raise ValueError('全部目标已完成；使用 start 从当前位置重新巡检')
        if not isinstance(session, str) or not session:
            raise ValueError('当前 LIO 会话未就绪')
        alignment = rigid(alignment)
        path = np.asarray(path_world, dtype=float)
        if path.ndim != 2 or path.shape[1] != 3 or not 1 <= len(path) <= 10000 or not np.isfinite(path).all():
            raise ValueError('Expected a bounded three-dimensional route')
        step = np.linalg.norm(np.diff(path, axis=0), axis=1)
        if np.any(step > .6) or np.any(step < .001):
            raise ValueError('Global route spacing must be 0.001..0.6 metres')
        inverse = np.linalg.inv(alignment)
        world_goals = []
        for goal in self.goals:
            p = inverse[:3, :3] @ goal.position + inverse[:3, 3]
            heading = inverse[:3, :3] @ [math.cos(goal.yaw), math.sin(goal.yaw), 0.]
            if np.linalg.norm(heading[:2]) < .5:
                raise ValueError('Goal heading is incompatible with gravity alignment')
            world_goals.append((p, math.atan2(heading[1], heading[0])))
        # Every pending goal must actually lie on the selected 3-D route.
        for position, _ in world_goals[index:]:
            if path_distance(position, path) > .03:
                raise ValueError('Planned route does not pass through every queued goal')
        self.index, self.session, self.alignment, self.path = index, session, alignment, path.copy()
        if goal_indices is None:
            indices, cursor = [], 0
            for position, _ in world_goals[index:]:
                cursor += int(np.argmin(np.linalg.norm(path[cursor:]-position, axis=1)))
                indices.append(cursor)
        else:
            indices = list(goal_indices)
            if (len(indices) != len(self.goals)-index or any(type(i) is not int for i in indices)
                    or indices != sorted(indices) or any(i < 0 or i >= len(path) for i in indices)):
                raise ValueError('Invalid sequential goal indices')
            for i, (position, _) in zip(indices, world_goals[index:]):
                if np.linalg.norm(path[i]-position) > .03:
                    raise ValueError('Goal index does not point to its 3-D destination')
        self.goal_indices, self.plan_start_index, self.progress = indices, index, 0.
        self.arc_lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        self.world_goals = world_goals
        self.phase, self.reason = 'ready', '路线已准备，等待运动门控预检'
        self.reached_since = None

    def activate(self):
        if self.phase != 'ready':
            raise ValueError('Only an explicitly prepared mission can acquire motion')
        self.phase, self.reason = 'running', ('连续回放建图轨迹，中途不停车' if self.continuous else '按队列巡检中')

    def pause(self, reason='操作者暂停；继续需要明确点击 resume'):
        self.phase, self.reason = 'paused', reason
        self.reached_since = None

    def fault(self, reason):
        self.phase, self.reason = 'fault', str(reason)
        self.reached_since = None

    def cancel(self):
        self.phase, self.reason, self.index = 'idle', '任务已取消，目标队列保留', 0
        self.path, self.alignment, self.session = None, None, None
        self.reached_since = None

    def check_route(self, position, session, alignment):
        if self.path is None or self.alignment is None or session != self.session:
            return False, '地图定位或当前建图会话已变化'
        try:
            current = rigid(alignment)
            delta = np.linalg.inv(self.alignment) @ current
            rotation = math.acos(float(np.clip((np.trace(delta[:3, :3])-1.)/2., -1., 1.)))
            if np.linalg.norm(delta[:3, 3]) > .015 or rotation > .01:
                return False, '锁定后的地图坐标发生变化，请重新定位并继续'
            if path_distance(position, self.path) > self.corridor:
                return False, '机器狗离开已验证的三维路线走廊'
        except (ValueError, TypeError, np.linalg.LinAlgError):
            return False, '无效的地图位姿或坐标变换'
        return True, 'ready'

    def tick(self, now, position, yaw, scan_command, *, armed, healthy, session, alignment,
             continuous_completed=False):
        """Return (vx, vy, yaw_rate), scan_execution_enabled, request_disarm."""
        zero = (0., 0., 0.)
        if self.phase not in ('running', 'aligning'):
            return zero, False, False
        valid, reason = self.check_route(position, session, alignment)
        if not healthy or not valid or not armed:
            self.fault(reason if not valid else ('定位或规划状态失效' if not healthy else '运动门控已停止'))
            return zero, False, True
        position = finite_vector(position, 3)
        if not math.isfinite(yaw) or not math.isfinite(now):
            self.fault('位姿或时钟无效')
            return zero, False, True
        if len(self.path) > 1:
            first = min(int(self.progress), len(self.path)-2)
            last = min(first+5, len(self.path)-1)
            a, delta = self.path[first:last], np.diff(self.path[first:last+1], axis=0)
            fraction = np.clip(np.sum((position-a)*delta, axis=1) /
                               np.maximum(np.sum(delta*delta, axis=1), 1e-12), 0., 1.)
            distances = np.linalg.norm(position-(a+fraction[:, None]*delta), axis=1)
            near = int(np.argmin(distances))
            if distances[near] <= self.corridor:
                self.progress = max(self.progress, first+near+float(fraction[near]))
        target, heading = self.world_goals[self.index]
        lower = min(int(self.progress), len(self.path)-1)
        progress_m = self.arc_lengths[lower]
        if lower+1 < len(self.path):
            progress_m += (self.progress-lower)*(self.arc_lengths[lower+1]-self.arc_lengths[lower])
        goal_m = self.arc_lengths[self.goal_indices[self.index-self.plan_start_index]]
        near_goal_index = progress_m >= goal_m-self.position_tolerance-1e-6
        distance = float(np.linalg.norm(target-position))
        if self.phase == 'running' and distance <= self.position_tolerance and near_goal_index:
            if self.continuous:
                if continuous_completed is True:
                    self.index = len(self.goals)
                    self.phase, self.reason = 'completed', '已按保存顺序到达建图轨迹终点，运动已停止'
                    return zero, False, True
            else:
                self.phase, self.reason, self.reached_since = 'aligning', '已到达目标，正在对齐朝向', None
        if self.phase == 'aligning':
            if distance > self.position_tolerance * 1.5:
                self.fault('朝向对齐时位置离开目标范围')
                return zero, False, True
            error = angle(heading-yaw)
            # Existing Go2 policy forbids an in-place half-turn. A target with
            # the opposite heading must be approached from another direction.
            if abs(error) > 2.8:
                self.fault('目标需要接近 180 度原地掉头，请修改到达方向')
                return zero, False, True
            if abs(error) <= self.yaw_tolerance:
                if self.reached_since is None:
                    self.reached_since = now
                if now-self.reached_since >= self.dwell:
                    self.index += 1
                    self.reached_since = None
                    if self.index >= len(self.goals):
                        self.phase, self.reason = 'completed', '本次多点巡检完成，运动已停止'
                        return zero, False, True
                    self.phase, self.reason = 'running', '前往下一个目标'
                return zero, False, False
            self.reached_since = None
            return (0., 0., max(-self.max_yaw, min(self.max_yaw, error))), False, False
        command = finite_vector(scan_command, 3)
        # Check a short forward command against the real 3-D route, retaining
        # measured Z. This is a conservative corridor check, not a support proof.
        prediction = position + .6*np.array([math.cos(yaw)*command[0]-math.sin(yaw)*command[1],
                                             math.sin(yaw)*command[0]+math.cos(yaw)*command[1], 0.])
        if path_distance(prediction, self.path) > self.corridor:
            self.fault('局部速度将离开已验证的三维路线走廊')
            return zero, False, True
        return tuple(map(float, command)), True, False

    def snapshot(self):
        return {'schema': 1, 'map_id': self.map_id, 'phase': self.phase,
                'reason': self.reason, 'completed': self.index, 'index': self.index, 'total': len(self.goals),
                'path_progress': self.progress,
                'continuous': self.continuous,
                'goals': [{**goal.as_dict(), 'completed': i < self.index} for i, goal in enumerate(self.goals)],
                'session_id': self.session, 'automatic_rearm': False}

    def save(self, directory, name):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
            raise ValueError('队列名只能用字母、数字、下划线和短横线')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (name+'.json')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2)+'\n')
        temporary.replace(path)
        return path

    def load(self, directory, name):
        if self.active:
            raise ValueError('巡检运行时不能加载另一队列')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
            raise ValueError('无效队列名')
        data = json.loads((Path(directory)/(name+'.json')).read_text())
        if data.get('schema') != 1 or data.get('map_id') != self.map_id:
            raise ValueError('队列不属于当前地图')
        goals = [Goal.parse(value) for value in data['goals']]
        if not 1 <= len(goals) <= 64 or type(data.get('completed')) is not int or not 0 <= data['completed'] <= len(goals):
            raise ValueError('无效的队列进度')
        self.goals, self.index = goals, data['completed']
        self.phase, self.reason = 'paused', '队列已加载；确认定位后点击 resume 或 start'
        self.path, self.alignment, self.session = None, None, None
        self.reached_since = None
