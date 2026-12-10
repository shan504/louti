"""Pure mission regressions: no ROS process or real robot API is used."""
from pathlib import Path
import ast
import json
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.patrol_mission_core import CommandFeedback, Goal, Mission, angle
from louti_bringup.patrol_mission import plan_saved_route, prepare_saved_replay
from louti_bringup.sensor_timing import sensor_timing, odometry_problem


def node_method(name, namespace):
    tree = ast.parse((ROOT/'src/louti_bringup/louti_bringup/patrol_mission.py').read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'PatrolNode')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<patrol-node>', 'exec'), namespace)
    return namespace[name]


def line(start, end, count=11):
    return np.linspace(start, end, count)


class SavedRouteWorkerTests(unittest.TestCase):
    def test_failed_robot_start_reports_map_coordinate_and_actual_resumed_goal_number(self):
        goal = Goal.parse({'floor_id':'floor_2', 'position':[3., 4., 3.46], 'yaw':0.})
        def blocked(start, goals):
            raise ValueError('机器人距离最近可通行单元 0.650 米，超过 0.400 米')
        with self.assertRaises(ValueError) as caught:
            plan_saved_route(SimpleNamespace(plan=blocked), [1., 2., .294], [goal], goal_offset=2)
        text = str(caught.exception)
        self.assertIn('第 3 个目标规划失败', text)
        self.assertIn('机器人起点 (1.000, 2.000, 0.294)', text)
        self.assertIn('floor_2 目标 (3.000, 4.000, 3.460)', text)
        self.assertIn('louti_map', text)
        self.assertIn('0.650 米', text)

    def test_later_leg_keeps_order_and_reports_previous_target_as_its_start(self):
        goals = [Goal.parse({'floor_id':'floor_1', 'position':[1., 0., .294], 'yaw':0.}),
                 Goal.parse({'floor_id':'floor_2', 'position':[2., 0., 3.46], 'yaw':0.})]
        calls = []
        def plan(start, targets):
            calls.append((start.copy(), np.asarray(targets[0]).copy()))
            if len(calls) == 2:
                raise ValueError('楼层之间没有已观测连通路线')
            return np.vstack([start, targets[0]])
        with self.assertRaisesRegex(ValueError, '第 2 个目标规划失败：上一目标点') as caught:
            plan_saved_route(SimpleNamespace(plan=plan), [0., 0., .294], goals)
        np.testing.assert_array_equal(calls[0][0], [0., 0., .294])
        np.testing.assert_array_equal(calls[1][0], goals[0].position)
        np.testing.assert_array_equal(calls[1][1], goals[1].position)
        self.assertIn('楼层之间没有已观测连通路线', str(caught.exception))


class ContinuousReplayTests(unittest.TestCase):
    def test_stationary_replay_has_no_elapsed_time_fault_and_progress_clears_warning(self):
        messages, faults = [], []
        node = SimpleNamespace(mission=SimpleNamespace(phase='running', index=0),
            execution_mode='replay', pose=np.eye(4), last_progress_pose=np.eye(4),
            last_progress_at=0., last_progress_warning_at=-math.inf, progress_warning='',
            gate_status={}, fail=faults.append,
            get_logger=lambda: SimpleNamespace(warning=messages.append))
        observe = node_method('observe_progress', {'np':np, 'math':math, 'angle':angle, 'json':json})
        for t in (1., 10., 10.1, 29., 30., 31., 120., 3600.):
            self.assertFalse(observe(node, t, 0., 0))
            self.assertEqual(node.mission.phase, 'running')
        self.assertFalse(faults)
        self.assertTrue(messages)
        self.assertIn('只提示', messages[-1])
        node.pose[0, 3] = .05
        self.assertFalse(observe(node, 3600.1, 0., 0))
        self.assertEqual(node.progress_warning, '')
        self.assertEqual(node.last_progress_at, 3600.1)
        node.execution_mode = 'patrol'
        self.assertTrue(observe(node, 3631., 0., 0))
        self.assertEqual(len(faults), 1)

    def make_mission(self, path):
        mission = Mission('survey-map', continuous=True)
        mission.add('survey-map', {'floor_id':'floor_2', 'position':path[-1].tolist(), 'yaw':math.pi})
        mission.begin('session', np.eye(4), path, goal_indices=[len(path)-1])
        mission.activate()
        return mission

    def tick(self, mission, now, pose, **kwargs):
        return mission.tick(now, pose, 0., (0., 0., 0.), armed=True, healthy=True,
                            session='session', alignment=np.eye(4), **kwargs)

    def test_continuous_route_never_dwells_and_stops_final_without_yaw_alignment(self):
        path = line([0., 0., .4], [2., 0., 1.4], 31)
        mission = self.make_mission(path)
        for index, point in enumerate(path[:-1]):
            command, enabled, disarm = self.tick(mission, index*.1, point)
            self.assertEqual(mission.phase, 'running')
            self.assertTrue(enabled)
            self.assertFalse(disarm)
        result = self.tick(mission, 3.1, path[-1], continuous_completed=True)
        self.assertEqual(result, ((0., 0., 0.), False, True))
        self.assertEqual(mission.phase, 'completed')
        self.assertEqual(mission.index, 1)
        self.assertIsNone(mission.reached_since)

    def test_closed_survey_does_not_complete_at_start_and_requires_follower_completion(self):
        outward = line([0., 0., .4], [2., 0., .4], 21)
        path = np.vstack([outward, outward[-2::-1]])
        mission = self.make_mission(path)
        for index in range(10):
            self.tick(mission, index*.1, path[0], continuous_completed=True)
        self.assertEqual(mission.phase, 'running')
        self.assertEqual(mission.index, 0)
        for index, point in enumerate(path):
            self.tick(mission, 2.+index*.1, point)
        self.assertEqual(mission.phase, 'running')
        self.tick(mission, 7., path[-1], continuous_completed=True)
        self.assertEqual(mission.phase, 'completed')

    def test_saved_replay_keeps_order_and_only_accepts_original_start(self):
        points = line([1., 2., .4], [3., 4., 3.4], 41)
        replay = SimpleNamespace(points=points)
        result, indices = prepare_saved_replay(replay, points[0]+[.05, 0., 0.], .2)
        np.testing.assert_array_equal(result, points)
        self.assertIsNot(result, points)
        self.assertEqual(indices, [40])
        result, indices = prepare_saved_replay(replay, points[0]+[0., .25, 0.], .4)
        np.testing.assert_array_equal(result, points)
        self.assertEqual(indices, [40])
        for start in (points[20], points[0]+[0., 0., .31]):
            with self.assertRaisesRegex(ValueError, '原建图起点'):
                prepare_saved_replay(replay, start, .4)
        with self.assertRaisesRegex(ValueError, '原建图起点'):
            prepare_saved_replay(replay, points[0]+[0., .25, 0.], .2)

    def test_replay_ready_requires_fresh_route_and_session_bound_status(self):
        node = SimpleNamespace(execution_mode='replay', replay_route_id='route-A', session='session-A',
            replay_status_rx=10., replay_status={'route_id':'route-A', 'session_id':'session-A',
                                               'ready':True, 'reason':'ready'})
        ready = node_method('replay_ready', {})
        self.assertEqual(ready(node, 10.), (True, 'ready'))
        self.assertFalse(ready(node, 10.51)[0])
        for field, wrong in (('route_id','old-route'), ('session_id','old-session'), ('ready','true')):
            previous = node.replay_status[field]
            node.replay_status[field] = wrong
            self.assertFalse(ready(node, 10.)[0])
            node.replay_status[field] = previous

    def test_replay_refuses_queue_changes_and_ambiguous_resume(self):
        errors = []
        node = SimpleNamespace(execution_mode='replay',
            operator_error=lambda exc, **kwargs: errors.append(str(exc)))
        action = node_method('on_action', {'json':json})
        for name in ('clear', 'undo', 'load:last_session', 'save:overwrite', 'resume'):
            action(node, SimpleNamespace(data=name))
            self.assertIn('连续', errors[-1])
        node_method('on_goal', {})(node, SimpleNamespace(data='{}'))
        self.assertIn('无需添加中间目标', errors[-1])

    def test_paused_replay_cannot_restart_from_an_arbitrary_saved_progress(self):
        path = line([0., 0., .4], [2., 0., .4], 21)
        mission = self.make_mission(path)
        mission.pause()
        self.assertEqual(self.tick(mission, 1., path[0]), ((0., 0., 0.), False, False))
        with self.assertRaisesRegex(ValueError, '中途恢复'):
            mission.begin('session', np.eye(4), path, resume=True)


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.mission = Mission('map-A')
        self.mission.add('map-A', {'floor_id': 'floor_2', 'position': [1., 0., 3.4], 'yaw': .5})
        self.path = line([0., 0., .4], [1., 0., 3.4], 31)
        self.mission.begin('session-A', np.eye(4), self.path)

    def tick(self, now, position, yaw=.5, command=(.1, 0., 0.), **kwargs):
        defaults = dict(armed=True, healthy=True, session='session-A', alignment=np.eye(4))
        defaults.update(kwargs)
        return self.mission.tick(now, position, yaw, command, **defaults)

    def test_queue_and_prepare_never_imply_motion(self):
        self.assertEqual(self.mission.phase, 'ready')
        self.assertEqual(self.tick(1., self.path[0]), ((0., 0., 0.), False, False))
        self.assertEqual(self.mission.index, 0)

    def test_same_xy_wrong_floor_never_completes(self):
        self.mission.activate()
        command, enabled, disarm = self.tick(1., [1., 0., .4])
        self.assertFalse(enabled)
        self.assertTrue(disarm)
        self.assertEqual(self.mission.phase, 'fault')
        self.assertEqual(self.mission.index, 0)

    def test_arrival_requires_traversal_xyz_heading_and_dwell(self):
        self.mission.activate()
        for i, point in enumerate(self.path):
            self.tick(i*.1, point, yaw=.2, command=(0., 0., 0.))
        self.assertEqual(self.mission.phase, 'aligning')
        command, enabled, disarm = self.tick(3.2, self.path[-1], yaw=.2)
        self.assertFalse(enabled)
        self.assertGreater(command[2], 0)
        self.assertEqual(command[:2], (0., 0.))
        self.tick(3.3, self.path[-1], yaw=.5)
        self.assertEqual(self.mission.index, 0)
        _, enabled, disarm = self.tick(4., self.path[-1], yaw=.5)
        self.assertTrue(disarm)
        self.assertFalse(enabled)
        self.assertEqual(self.mission.phase, 'completed')
        self.assertEqual(self.mission.index, 1)

    def test_fault_does_not_rearm_when_health_recovers(self):
        self.mission.activate()
        self.assertTrue(self.tick(1., self.path[0], healthy=False)[2])
        self.assertEqual(self.mission.phase, 'fault')
        self.assertEqual(self.tick(2., self.path[0]), ((0., 0., 0.), False, False))
        self.assertEqual(self.mission.phase, 'fault')

    def test_session_or_frozen_alignment_change_stops(self):
        self.mission.activate()
        self.assertTrue(self.tick(1., self.path[0], session='new-session')[2])
        self.mission.begin('session-A', np.eye(4), self.path, resume=True)
        self.mission.activate()
        moved = np.eye(4)
        moved[2, 3] = .03
        self.assertTrue(self.tick(2., self.path[0], alignment=moved)[2])
        self.assertEqual(self.mission.phase, 'fault')

    def test_plan_targets_and_yaw_use_inverse_full_rigid_transform(self):
        a, b = .15, .4
        roll = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
        yaw = np.array([[np.cos(b), -np.sin(b), 0.], [np.sin(b), np.cos(b), 0.], [0., 0., 1.]])
        alignment = np.eye(4)
        alignment[:3, :3], alignment[:3, 3] = yaw @ roll, [2., 3., .8]
        inverse = np.linalg.inv(alignment)
        path_world = self.path @ inverse[:3, :3].T + inverse[:3, 3]
        self.mission.pause()
        self.mission.begin('session-A', alignment, path_world)
        goal, heading = self.mission.world_goals[0]
        np.testing.assert_allclose(alignment[:3, :3] @ goal+alignment[:3, 3], [1., 0., 3.4], atol=1e-12)
        target = inverse[:3, :3] @ [np.cos(.5), np.sin(.5), 0.]
        self.assertAlmostEqual(heading, np.arctan2(target[1], target[0]))

    def test_queue_roundtrip_is_map_bound_paused_and_keeps_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            self.mission.pause()
            self.mission.index = 1
            self.mission.save(directory, 'two_floors')
            loaded = Mission('map-A')
            loaded.load(directory, 'two_floors')
            self.assertEqual(loaded.phase, 'paused')
            self.assertEqual(loaded.index, 1)
            self.assertEqual(loaded.goals[0], self.mission.goals[0])
            with self.assertRaises(ValueError):
                Mission('map-B').load(directory, 'two_floors')
            with self.assertRaises(ValueError):
                loaded.save(directory, '../unsafe')

    def test_current_goal_cannot_skip_a_loop_by_same_xyz(self):
        mission = Mission('loop-map')
        mission.add('loop-map', {'floor_id': 'floor_1', 'position': [0., 0., .4], 'yaw': 0.})
        path = np.vstack((line([0., 0., .4], [3., 0., .4], 31),
                          line([3., 0., .4], [3., 2., .4], 21)[1:],
                          line([3., 2., .4], [0., 2., .4], 31)[1:],
                          line([0., 2., .4], [0., 0., .4], 21)[1:]))
        mission.begin('session-A', np.eye(4), path, goal_indices=[len(path)-1])
        mission.activate()
        for i in range(100):
            mission.tick(i*.02, path[0], 0., (0., 0., 0.), armed=True, healthy=True,
                         session='session-A', alignment=np.eye(4))
        self.assertEqual(mission.phase, 'running')
        self.assertEqual(mission.index, 0)
        self.assertLess(mission.progress, 2)

    def test_bad_goal_or_route_rejected(self):
        with self.assertRaises(ValueError):
            Goal.parse({'floor_id': 'f', 'position': [1, 2, np.nan], 'yaw': 0.})
        self.mission.pause()
        with self.assertRaises(ValueError):
            self.mission.begin('session', np.eye(4), [[0., 0., 0.], [1., 0., 3.4]])
        with self.assertRaises(ValueError):
            self.mission.add('map-B', {'floor_id': 'f', 'position': [1, 2, 3], 'yaw': 0.})

    def test_heading_stage_starts_before_scan_consumes_endpoint_at_twelve_cm(self):
        mission = Mission('flat-map')
        mission.add('flat-map', {'floor_id': 'floor_1', 'position': [1.05, 0., .4], 'yaw': .5})
        path = line([0., 0., .4], [1.05, 0., .4], 8)
        mission.begin('session-A', np.eye(4), path)
        mission.activate()
        for i, position in enumerate(path[:-1]):
            mission.tick(i*.1, position, 0., (0., 0., 0.), armed=True, healthy=True,
                         session='session-A', alignment=np.eye(4))
        command, enabled, _ = mission.tick(1., [.94, 0., .4], 0., (0., 0., 0.),
            armed=True, healthy=True, session='session-A', alignment=np.eye(4))
        self.assertEqual(mission.phase, 'aligning')
        self.assertFalse(enabled)
        self.assertGreater(command[2], 0.)

    def test_pause_resets_motion_and_requires_explicit_new_begin(self):
        self.mission.activate()
        self.mission.pause()
        self.assertEqual(self.tick(2., self.path[0]), ((0., 0., 0.), False, False))
        with self.assertRaises(ValueError):
            self.mission.activate()
        self.mission.begin('session-A', np.eye(4), self.path, resume=True)
        self.assertEqual(self.mission.phase, 'ready')

    def test_late_successful_arm_response_after_pause_stops_and_clears_pending_future(self):
        self.mission.pause()
        stops, outputs = [], []
        publisher = SimpleNamespace(publish=outputs.append)
        def twist():
            return SimpleNamespace(linear=SimpleNamespace(x=0., y=0.), angular=SimpleNamespace(z=0.))
        node = SimpleNamespace(mission=self.mission, last_tick=1.,
            execution_mode='patrol', replay_ready=lambda now: (True, ''),
            reap_scan=lambda now: None, arm_future=SimpleNamespace(done=lambda: True),
            arm_accepted_at=1., request_disarm=lambda: stops.append(True), armed=False,
            pending_start=None, healthy=lambda now: False, ownership_valid=lambda: True,
            map_status={}, scan_process=None, scan_rx=0.,
            execution_pub=publisher, route_valid_pub=publisher, route_status_pub=publisher,
            active_pub=publisher, command_pub=publisher, last_status_at=1.,
            fail=lambda why: self.fail(why), publish_status=lambda: None)
        tick = node_method('tick', {'time': SimpleNamespace(monotonic=lambda: 1.1),
            'Bool': lambda **kw: SimpleNamespace(**kw), 'String': lambda **kw: SimpleNamespace(**kw),
            'Twist': twist})
        tick(node)
        self.assertIsNone(node.arm_future)
        self.assertIsNone(node.arm_accepted_at)
        self.assertEqual(stops, [True])
        self.assertEqual(self.mission.phase, 'paused')
        self.assertEqual((outputs[-1].linear.x, outputs[-1].linear.y, outputs[-1].angular.z), (0., 0., 0.))

    def test_new_session_resets_old_pose_watermark_even_when_idle(self):
        node = SimpleNamespace(session='old', mission=Mission('map-A'), pose=np.eye(4),
            alignment=np.eye(4), pose_stamp=999999., pose_rx=2., alignment_rx=2.,
            body_valid=True, map_valid=True, map_status={'session_id': 'old'}, map_status_rx=2.)
        callback = node_method('on_session', {'math': math})
        callback(node, SimpleNamespace(data='new'))
        self.assertEqual(node.pose_stamp, 0.)
        self.assertIsNone(node.pose)
        self.assertIsNone(node.alignment)
        self.assertFalse(node.map_valid)

    def test_source_age_expires_before_fresh_receipt_window(self):
        node = SimpleNamespace(timing=sensor_timing(), pose=np.eye(4), alignment=np.eye(4), session='s', map_valid=True,
            body_valid=True, pose_rx=10., pose_stamp=100., alignment_rx=10., map_valid_rx=10.,
            body_valid_rx=10., map_status_rx=10., map=SimpleNamespace(map_id='map-A'),
            map_status={'map_id': 'map-A', 'session_id': 's'},
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100.5e9))))
        healthy = node_method('healthy', {})
        self.assertFalse(healthy(node, 10.25))

    def test_start_rejection_survives_unrelated_successful_goal_and_periodic_status(self):
        feedback = CommandFeedback()
        feedback.record('start', False, '未启动：尚未设置地图初始位姿')
        feedback.record('goal', True, '已添加第 1 个目标', goal_number=1)
        first, second = feedback.status(), feedback.status()
        self.assertEqual(first, second)
        self.assertEqual(first['last_command']['goal_number'], 1)
        self.assertEqual(first['feedback_seq'], 2)
        self.assertIn('初始位姿', first['operator_error'])
        self.assertEqual(first['operator_errors']['motion'], first['operator_error'])
        feedback.record('start', True, '正在准备')
        self.assertEqual(feedback.status()['operator_error'], '')

    def test_missing_localization_reports_specific_position_seed_instruction(self):
        mission = Mission('map-A')
        mission.add('map-A', {'floor_id': 'floor_1', 'position': [0, 0, .4], 'yaw': 0.})
        node = SimpleNamespace(timing=sensor_timing(), mission=mission, arm_future=None, armed=False, armed_rx=10.,
            body_status='', body_status_rx=-math.inf,
            pose=np.eye(4), session='s', body_valid=True, body_valid_rx=10., pose_rx=10.,
            pose_stamp=100., map=SimpleNamespace(map_id='map-A'), map_status_rx=10.,
            map_status={'map_id': 'map-A', 'session_id': 's', 'seed_floor': None,
                        'initial_pose_mode': 'manual'},
            map_valid=False, map_valid_rx=10., alignment=None, alignment_rx=0.,
            ownership_valid=lambda: True,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100e9))))
        blockers = node_method('start_blockers', {})(node, 10.)
        self.assertEqual(len(blockers), 1)
        self.assertIn('尚未设置地图初始位姿', blockers[0])
        self.assertIn('拖出朝向', blockers[0])

    def test_saved_start_waits_for_body_pose_without_requesting_manual_seed(self):
        mission = Mission('map-A')
        mission.add('map-A', {'floor_id': 'floor_1', 'position': [0, 0, .4], 'yaw': 0.})
        node = SimpleNamespace(timing=sensor_timing(), mission=mission, arm_future=None, armed=False, armed_rx=10.,
            body_status='', body_status_rx=-math.inf,
            pose=None, session='s', body_valid=False, body_valid_rx=0., pose_rx=0.,
            pose_stamp=0., map=SimpleNamespace(map_id='map-A'), map_status_rx=10.,
            map_status={'map_id': 'map-A', 'session_id': 's', 'seed_floor': None,
                        'initial_pose_mode': 'saved-start', 'seed_status': 'absent'},
            map_valid=False, map_valid_rx=10., alignment=None, alignment_rx=0.,
            ownership_valid=lambda: True,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100e9))))
        blockers = node_method('start_blockers', {})(node, 10.)
        self.assertEqual(len(blockers), 2)
        self.assertIn('等待实时机身位姿，随后自动采用保存起点定位', blockers)
        self.assertNotIn('拖出朝向', '；'.join(blockers))
        self.assertIsNone(node.pose)
        self.assertFalse(node.map_valid)

    def test_fresh_upstream_fault_is_in_start_rejection_but_stale_fault_is_not_current(self):
        mission = Mission('map-A')
        mission.add('map-A', {'floor_id':'floor_1', 'position':[0., 0., .4], 'yaw':0.})
        node = SimpleNamespace(timing=sensor_timing(), mission=mission, arm_future=None, armed=False, armed_rx=10.,
            body_status='FAST-LIO odometry stream or source timed out', body_status_rx=9.8,
            pose=None, session='s', body_valid=False, body_valid_rx=10., pose_rx=0., pose_stamp=0.,
            map=SimpleNamespace(map_id='map-A'), map_status_rx=10.,
            map_status={'map_id':'map-A', 'session_id':'s', 'seed_floor':None,
                        'initial_pose_mode':'saved-start', 'seed_status':'absent'},
            map_valid=False, map_valid_rx=10., alignment=None, alignment_rx=0.,
            ownership_valid=lambda: True)
        blockers_method = node_method('start_blockers', {})
        errors = []
        node.start_blockers = lambda now: blockers_method(node, now)
        node.operator_error = lambda exc, **kwargs: errors.append((str(exc), kwargs))
        action = node_method('on_action', {'time':SimpleNamespace(monotonic=lambda:10.), 'json':json})
        for pose in (None, np.eye(4)):
            node.pose = pose
            action(node, SimpleNamespace(data='start'))
            self.assertIn('上游里程计状态：FAST-LIO odometry stream or source timed out', errors[-1][0])
            self.assertIn('先恢复实时机身位姿', errors[-1][0])
            self.assertNotIn('随后自动', errors[-1][0])
            self.assertFalse(node.body_valid)
        node.body_status_rx = 9.49
        action(node, SimpleNamespace(data='start'))
        self.assertNotIn('timed out', errors[-1][0])
        self.assertIn('等待', errors[-1][0])

    def test_body_status_callback_only_records_diagnostic_text_and_receipt_time(self):
        node = SimpleNamespace(body_status='', body_status_rx=0., body_valid=False, pose=None)
        node_method('on_body_status', {'time':SimpleNamespace(monotonic=lambda:10.)})(
            node, SimpleNamespace(data='  Sensor clock invalid  '))
        self.assertEqual(node.body_status, 'Sensor clock invalid')
        self.assertEqual(node.body_status_rx, 10.)
        self.assertFalse(node.body_valid)
        self.assertIsNone(node.pose)

    def test_seed_rejection_reports_latest_error_in_manual_and_saved_start_modes(self):
        mission = Mission('map-A')
        mission.add('map-A', {'floor_id': 'floor_1', 'position': [0, 0, .4], 'yaw': 0.})
        node = SimpleNamespace(timing=sensor_timing(), mission=mission, arm_future=None, armed=False, armed_rx=10.,
            body_status='', body_status_rx=-math.inf,
            pose=np.eye(4), session='s', body_valid=True, body_valid_rx=10., pose_rx=10.,
            pose_stamp=100., map=SimpleNamespace(map_id='map-A'), map_status_rx=10.,
            map_status={}, map_valid=False, map_valid_rx=10., alignment=None, alignment_rx=0.,
            ownership_valid=lambda: True,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100e9))))
        blockers_method = node_method('start_blockers', {})
        for mode in ('manual', 'saved-start'):
            for error in ('保存起点与当前机身高度不符', None):
                with self.subTest(mode=mode, seed_error=error):
                    node.map_status = {'map_id': 'map-A', 'session_id': 's', 'seed_floor': None,
                        'initial_pose_mode': mode, 'seed_status': 'rejected', 'seed_error': error,
                        'reason': '实时机身位姿已过期'}
                    blockers = blockers_method(node, 10.)
                    self.assertEqual(len(blockers), 1)
                    self.assertIn(error or '实时机身位姿已过期', blockers[0])
                    self.assertNotIn('拖出朝向', blockers[0])
                    self.assertNotIn('随后自动', blockers[0])

    def test_accepted_goal_immediately_acknowledges_number_and_does_not_arm(self):
        mission, acknowledgements = Mission('map-A'), []
        node = SimpleNamespace(mission=mission,
            map=SimpleNamespace(map_id='map-A', snap_goal=lambda floor, x, y: np.array([x, y, .4])),
            persist=lambda: None, publish_visuals=lambda: None,
            acknowledge=lambda *a, **kw: acknowledgements.append((a, kw)),
            operator_error=lambda *a, **kw: self.fail(str(a)))
        value = {'map_id': 'map-A', 'floor_id': 'floor_1', 'position': [1., 2., .4], 'yaw': .2}
        node_method('on_goal', {'json': json, 'Goal': Goal, 'np': np})(node,
            SimpleNamespace(data=json.dumps(value)))
        self.assertEqual(len(mission.goals), 1)
        self.assertEqual(mission.phase, 'idle')
        args, details = acknowledgements[0]
        self.assertEqual(args[:2], ('goal', True))
        self.assertIn('第 1 个目标', args[2])
        self.assertEqual(details['goal_number'], 1)
        self.assertEqual(details['floor_id'], 'floor_1')

    def test_start_blocker_is_acknowledged_without_starting_or_arming(self):
        errors = []
        node = SimpleNamespace(start_blockers=lambda now: ['尚未设置地图初始位姿'],
                               operator_error=lambda exc, **kw: errors.append((str(exc), kw)))
        node_method('on_action', {'time': SimpleNamespace(monotonic=lambda: 10.), 'json': json})(
            node, SimpleNamespace(data='start'))
        self.assertEqual(errors[0][1]['command'], 'start')
        self.assertIn('未启动', errors[0][0])
        self.assertIn('初始位姿', errors[0][0])

    def test_full_map_markers_include_visible_number_and_floor_for_every_goal(self):
        class Marker:
            DELETEALL, ARROW, TEXT_VIEW_FACING, ADD = 3, 0, 9, 0
            def __init__(self):
                self.header = SimpleNamespace()
                self.pose = SimpleNamespace(position=SimpleNamespace(x=0., y=0., z=0.),
                                            orientation=SimpleNamespace(x=0., y=0., z=0., w=0.))
                self.scale = SimpleNamespace(x=0., y=0., z=0.)
        mission = Mission('map-A')
        mission.add('map-A', {'floor_id': 'floor_1', 'position': [1, 2, .4], 'yaw': 0.})
        mission.add('map-A', {'floor_id': 'floor_2', 'position': [1, 2, 3.4], 'yaw': .5})
        outputs = []
        node = SimpleNamespace(mission=mission, route_map=None,
            map=SimpleNamespace(floors=[{'id': 'floor_1', 'label': '一楼'}, {'id': 'floor_2', 'label': '二楼'}]),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 'stamp')),
            goals_pub=SimpleNamespace(publish=outputs.append), path_pub=SimpleNamespace(publish=lambda p: None))
        node_method('publish_visuals', {'Marker': Marker,
            'MarkerArray': lambda: SimpleNamespace(markers=[]),
            'RosPath': lambda: SimpleNamespace(header=SimpleNamespace(), poses=[]),
            'ColorRGBA': lambda **kw: SimpleNamespace(**kw), 'math': math})(node)
        labels = [m for m in outputs[0].markers if getattr(m, 'ns', '') == 'patrol_goal_labels']
        self.assertEqual([m.text for m in labels], ['1 · 一楼', '2 · 二楼'])
        self.assertEqual([m.header.frame_id for m in labels], ['louti_map', 'louti_map'])
        self.assertAlmostEqual(labels[1].pose.position.z, 3.65)


if __name__ == '__main__':
    unittest.main()
