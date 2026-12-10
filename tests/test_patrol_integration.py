"""Offline frame/mission/gate integration; never opens a robot or ROS interface."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.geometry import transform
from louti_bringup.patrol_mission_core import Mission
from louti_bringup.safety import SafetyGate


def route_between(*vertices):
    rows = [np.asarray(vertices[0], dtype=float)]
    for a, b in zip(vertices, vertices[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.linalg.norm(b-a) / .2)))
        rows.extend(a + (b-a) * i/n for i in range(1, n+1))
    return np.asarray(rows)


def initialize_gate(now):
    gate = SafetyGate()
    for name in gate.SENSOR_NAMES:
        gate.update_sensor(name, now, True)
    gate.update_command(now, 0., 0., 0.)
    accepted, reason = gate.arm(now)
    if not accepted:
        raise AssertionError(reason)
    return gate


class PatrolIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.session = 'current-lio-session'
        self.map_id = 'saved-multifloor-map'
        self.mission = Mission(self.map_id)
        self.mission.add(self.map_id, {'floor_id': 'floor_2',
            'position': [0., 0., 3.4], 'yaw': .8})
        # A tilted and translated live frame makes a sign/axis shortcut fail.
        axis = np.array([.25, -.3, 1.])
        axis /= np.linalg.norm(axis)
        self.alignment = transform([2.4, -1.2, .6],
            [*(axis*np.sin(.18)), np.cos(.18)])
        self.map_path = route_between([0., 0., .4], [3., 0., 3.4], [0., 0., 3.4])
        inv = np.linalg.inv(self.alignment)
        self.world_path = self.map_path @ inv[:3, :3].T + inv[:3, 3]
        self.mission.begin(self.session, self.alignment, self.world_path)

    def test_same_xy_on_lower_floor_never_completes_upstairs_goal(self):
        self.mission.activate()
        position = self.world_path[0]
        cmd, enabled, disarm = self.mission.tick(1., position, 0., (0., 0., 0.),
            armed=True, healthy=True, session=self.session, alignment=self.alignment)
        self.assertEqual(self.mission.phase, 'running')
        self.assertEqual(self.mission.index, 0)
        self.assertTrue(enabled)
        self.assertFalse(disarm)
        reconstructed = self.world_path @ self.alignment[:3, :3].T + self.alignment[:3, 3]
        np.testing.assert_allclose(reconstructed, self.map_path, atol=1e-12)
        self.assertAlmostEqual(np.ptp(reconstructed[:, 2]), 3.)
        desired_world, desired_yaw = self.mission.world_goals[0]
        np.testing.assert_allclose(desired_world, self.world_path[-1], atol=1e-12)
        expected = self.alignment[:3, :3].T @ [np.cos(.8), np.sin(.8), 0.]
        self.assertAlmostEqual(desired_yaw, np.arctan2(expected[1], expected[0]))

    def test_map_alignment_change_stops_gate_and_recovery_does_not_rearm(self):
        self.mission.activate()
        gate = initialize_gate(1.)
        changed = self.alignment.copy()
        changed[2, 3] += .04
        command, enabled, request_disarm = self.mission.tick(1.01, self.world_path[0], 0.,
            (.1, 0., 0.), armed=gate.armed, healthy=True, session=self.session,
            alignment=changed)
        self.assertTrue(request_disarm)
        self.assertFalse(enabled)
        gate.update_sensor('route', 1.01, not request_disarm)
        gate.update_command(1.01, *command)
        self.assertEqual(gate.step(1.02).kind, 'stop')
        self.assertFalse(gate.armed)
        for name in gate.SENSOR_NAMES:
            gate.update_sensor(name, 1.03, True)
        gate.update_command(1.03, .1, 0., 0.)
        command, enabled, _ = self.mission.tick(1.03, self.world_path[0], 0., (.1, 0., 0.),
            armed=False, healthy=True, session=self.session, alignment=self.alignment)
        self.assertEqual(command, (0., 0., 0.))
        self.assertFalse(enabled)
        self.assertEqual(self.mission.phase, 'fault')
        self.assertFalse(gate.armed)

    def test_new_lio_session_rejects_a_still_fresh_saved_route(self):
        self.mission.activate()
        command, enabled, request_disarm = self.mission.tick(1., self.world_path[0], 0.,
            (.1, 0., 0.), armed=True, healthy=True, session='restarted-lio-session',
            alignment=self.alignment)
        self.assertEqual(command, (0., 0., 0.))
        self.assertFalse(enabled)
        self.assertTrue(request_disarm)
        self.assertEqual(self.mission.phase, 'fault')

    def test_saved_map_floor_click_registration_and_route_share_one_frame(self):
        from louti_bringup.patrol_map import PatrolMap, write_map
        from louti_bringup.patrol_localization import ICPMatcher, apply_transform
        sys.path.insert(0, str(ROOT / 'visualization'))
        from patrol_display import FloorSelection, FLOOR_FRAME
        rng = np.random.default_rng(50)
        surfaces = []
        for height in (0., 3.):
            xy = rng.uniform(-3, 3, (1000, 2))
            surfaces.append(np.c_[xy, np.full(1000, height)])
            yz = rng.uniform([-3, height], [3, height+2.6], (1000, 2))
            surfaces.append(np.c_[np.full(1000, -3), yz])
            xz = rng.uniform([-3, height], [3, height+2.6], (1000, 2))
            surfaces.append(np.c_[xz[:, 0], np.full(1000, 3), xz[:, 1]])
        cloud = np.c_[np.vstack(surfaces), np.ones(6000)].astype('f4')
        floor_labels = np.full(len(self.map_path), -1, dtype=np.int16)
        floor_labels[np.isclose(self.map_path[:, 2], .4)] = 0
        floor_labels[np.isclose(self.map_path[:, 2], 3.4)] = 1
        floors = [{'id': 'floor_1', 'label': '一楼', 'z': 0., 'body_z': .4, 'body_height': .4},
                  {'id': 'floor_2', 'label': '二楼', 'z': 3., 'body_z': 3.4, 'body_height': .4}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'two_storeys'
            write_map(path, cloud, self.map_path,
                np.tile([0., 0., 0., 1.], (len(self.map_path), 1)), floors,
                self.map_path, np.c_[np.arange(len(self.map_path)-1), np.arange(1, len(self.map_path))],
                floor_labels, {'source': 'synthetic integration fixture'})
            saved = PatrolMap(path)
            selection = FloorSelection(saved, 1_000_000_000)
            selection.select('floor_2', 2_000_000_000)
            goal = selection.resolve(FLOOR_FRAME, [0., 0., 0.],
                [0., 0., np.sin(.4), np.cos(.4)], 3_000_000_000, 3_000_000_000)
            self.assertEqual(goal['floor_id'], 'floor_2')
            self.assertAlmostEqual(goal['position'][2], 3.4)
            path_map = saved.plan([0., 0., .4], [goal['position']])
            self.assertGreater(path_map[:, 0].max(), 2.9)  # the surveyed stair, not vertical XY shortcut
            truth = transform([1.2, -.6, .1], [0., 0., np.sin(.1), np.cos(.1)])
            source = apply_transform(cloud, np.linalg.inv(truth))
            body_world = np.linalg.inv(truth) @ transform([0., 0., .4], [0., 0., 0., 1.])
            guess = truth.copy()
            guess[0, 3] += .05
            match = ICPMatcher(cloud, max_source=3000).align(source, guess, body_world, deadline_sec=3.)
            self.assertTrue(match.accepted, match.reason)
            np.testing.assert_allclose(match.matrix, truth, atol=.01)
            mission = Mission(saved.map_id)
            mission.add(saved.map_id, goal)
            inverse = np.linalg.inv(match.matrix)
            path_world = apply_transform(path_map, inverse)
            mission.begin(self.session, match.matrix, path_world)
            np.testing.assert_allclose(mission.world_goals[0][0], path_world[-1], atol=.01)
            self.assertEqual(mission.phase, 'ready')


if __name__ == '__main__':
    unittest.main()
