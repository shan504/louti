"""Pure mission regressions: no ROS process or real robot API is used."""
from pathlib import Path
import ast
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.patrol_mission_core import Goal, Mission


def node_method(name, namespace):
    tree = ast.parse((ROOT/'src/louti_bringup/louti_bringup/patrol_mission.py').read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'PatrolNode')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<patrol-node>', 'exec'), namespace)
    return namespace[name]


def line(start, end, count=11):
    return np.linspace(start, end, count)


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
        node = SimpleNamespace(pose=np.eye(4), alignment=np.eye(4), session='s', map_valid=True,
            body_valid=True, pose_rx=10., pose_stamp=100., alignment_rx=10., map_valid_rx=10.,
            body_valid_rx=10., map_status_rx=10., map=SimpleNamespace(map_id='map-A'),
            map_status={'map_id': 'map-A', 'session_id': 's'},
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100.5e9))))
        healthy = node_method('healthy', {})
        self.assertFalse(healthy(node, 10.25))


if __name__ == '__main__':
    unittest.main()
