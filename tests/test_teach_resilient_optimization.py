"""New recording profile: no motor commands; legacy route behavior unchanged."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from test_taught_route import archive, state_at, record
from test_survey_replay import survey
from louti_bringup.taught_route import TeachingCapture, TeachingRoute, load_replay_route
from louti_bringup.survey_replay import extract_survey_replay
from louti_bringup.taught_optimization import optimize_stair_route, bounded_smooth


def start():
    c = TeachingCapture(TeachingRoute(archive(), resilient=True), resilient=True)
    c.step(state_at(0., [0., 0., .3]), 0., 100.)
    c.step(state_at(1., [0., 0., .3]), 1., 101.)
    return c


class ResilientTeachingTests(unittest.TestCase):
    def test_short_live_dropout_waits_then_rejoins_original_source_stamps(self):
        c = start()
        for t in (1.1, 1.7, 2.2):
            state = state_at(t, [.03, 0., .3]); state['live'] = False
            self.assertIn('等待恢复', c.step(state, t, 100.+t))
            self.assertIsNone(c.recorder.fault)
        c.step(state_at(2.6, [.06, 0., .3]), 2.6, 102.6)
        for i in range(1, 31):
            t = 2.6+i*.1
            c.step(state_at(t, [.06+i*.02, 0., .3]), t, 100.+t)
        self.assertEqual(c.recorder.stamps[:2], [101., 102.6])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            c.save(path, optimize_stairs=True)
            loaded = load_replay_route(archive(), path)
            self.assertAlmostEqual(loaded.points[-1, 0], .66)
            self.assertLessEqual(np.linalg.norm(np.diff(loaded.points, axis=0), axis=1).max(), .07500001)
            report = json.loads(path.read_text())['prepared_route']['report']
            self.assertEqual(len(report['source_gap_repairs']), 1)
            self.assertAlmostEqual(report['source_gap_repairs'][0]['source_gap_sec'], 1.6)

    def test_q_during_live_loss_does_not_label_a_truncated_prefix_complete(self):
        c = start()
        for i in range(1, 30):
            t = 1.+i*.1
            c.step(state_at(t, [i*.02, 0., .3]), t, 100.+t)
        state = state_at(4., [.6,0.,.3]); state['live'] = False
        c.step(state, 4., 104.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            with self.assertRaisesRegex(ValueError, '终点尚未确认'):
                c.save(path, optimize_stairs=True)
            self.assertFalse(path.exists())

    def test_no_map_reconfirmation_deadline_even_for_long_second_flight(self):
        c = start()
        for i in range(1, 1501):
            t = 1.+i*.1
            c.step(state_at(t, [i*.01, 0., .3+i*.002], valid=False), t, 100.+t)
        self.assertEqual(len(c.recorder.positions), 1501)
        self.assertIsNone(c.recorder.fault)

    def test_long_loss_keeps_capture_alive_but_cannot_invent_missing_stair_flight(self):
        c = start()
        state = state_at(20., [1., 0., 1.3]); state['live'] = False
        self.assertIn('等待恢复', c.step(state, 20., 120.))
        label = c.step(state_at(20.1, [1., 0., 1.3]), 20.1, 120.1)
        self.assertIn('录制连接待处理', label)
        self.assertEqual(len(c.recorder.positions), 1)
        self.assertIn('录制连接待处理', c.step(state_at(21., [1.1, 0., 1.3]), 21., 121.))
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            c.save(Path(folder)/'not_complete.json')

    def test_session_jump_and_reverse_time_are_not_joined_in_relaxed_profile(self):
        for changes in (dict(session='new'), dict(body_stamp=100.9)):
            c = start(); state = state_at(1.1, [.02, 0., .3]); state.update(changes)
            self.assertIn('录制连接待处理', c.step(state, 1.1, 101.1))
            self.assertEqual(len(c.recorder.positions), 1)

    def test_gap_endpoint_movement_bound_is_checked_when_loading_too(self):
        c = start()
        c.step(state_at(2.5, [.14, 0., .3]), 2.5, 102.5)
        for i in range(1, 10):
            t = 2.5+i*.1
            c.step(state_at(t, [.14+i*.02, 0., .3]), t, 100.+t)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'; c.save(path)
            data = json.loads(path.read_text())
            data['positions'][1][0] = .20
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, '15 厘米'):
                load_replay_route(archive(), path)


class NewRouteOptimizationTests(unittest.TestCase):
    def test_actual_midflight_reverse_pocket_is_removed_and_next_target_is_ahead(self):
        data = json.loads((Path(__file__).parent/'fixtures/stair_midflight_backtrack_20261210.json').read_text())
        p = np.asarray(data['points'])
        m = SimpleNamespace(trajectory=p, trajectory_quaternions=np.tile([0.,0.,0.,1.], (len(p),1)),
                            metadata={'start_body_pose': {'position':p[0].tolist()}})
        original = extract_survey_replay(m)
        result, report = optimize_stair_route(original)
        self.assertEqual(report['local_pockets_removed'], 1)
        self.assertGreater(original.length_m-result.length_m, .40)
        self.assertTrue(np.all(np.diff(result.points[:,1]) >= -.011))
        sample = data['sample']; position = np.asarray(sample['position'])
        from louti_bringup.survey_follower import SurveyFollower
        follower = SurveyFollower(result.points, max_speed=.3, max_yaw=.35,
                                  corridor=.4, collision_check_enabled=False)
        # Recover the local geometric location, not an arbitrary later floor.
        index = int(np.argmin(np.linalg.norm(result.points-position, axis=1)))
        target = follower.point(min(follower.total, follower.arc[index]+.3))
        bearing = math.atan2(target[1]-position[1], target[0]-position[0])
        error = math.atan2(math.sin(bearing-sample['yaw_rad']), math.cos(bearing-sample['yaw_rad']))
        self.assertLess(abs(error), .6)
        np.testing.assert_array_equal(result.points[[0,-1]], p[[0,-1]])

    def test_platform_u_turn_and_two_heights_remain_in_order(self):
        corners = [[0,0,.3],[2,0,1.5],[2.4,0,1.5],[2.4,.5,1.5],
                   [2,.5,1.5],[0,.5,2.7],[-1,.5,2.7]]
        original = extract_survey_replay(survey(corners))
        result, report = optimize_stair_route(original)
        self.assertEqual(report['local_pockets_removed'], 0)
        previous = -1
        for point in corners:
            index = int(np.argmin(np.linalg.norm(result.points-point, axis=1)))
            self.assertGreater(index, previous); previous = index
            self.assertLess(np.linalg.norm(result.points[index]-point), .021)
        self.assertTrue(np.all(np.diff(result.points[:,2]) >= -1e-9))

    def test_real_riser_lateral_detour_and_terminal_return_are_not_flattened(self):
        routes = [
            [[0,0,.3],[.4,0,.3],[.32,0,.47],[.8,0,.47],[1.1,0,.47]],
            [[0,0,.3],[.4,0,.3],[.2,.3,.3],[.6,.3,.3],[.8,0,.3],[1.1,0,.3]],
            [[0,0,.3],[1.4,0,.3],[.3,0,.3]],
        ]
        for corners in routes:
            with self.subTest(corners=corners):
                result, report = optimize_stair_route(extract_survey_replay(survey(corners)))
                self.assertEqual(report['local_pockets_removed'], 0)
                np.testing.assert_array_equal(result.points[[0,-1]], np.asarray(corners)[[0,-1]])

    def test_fairing_reduces_small_zigzag_inside_two_cm_tube(self):
        x = np.linspace(0, 2, 41)
        points = np.column_stack((x, .008*np.cos(np.arange(41)*math.pi), .3+.2*x))
        result, shift = bounded_smooth(points)
        self.assertLess(np.linalg.norm(np.diff(result, n=2, axis=0)), np.linalg.norm(np.diff(points, n=2, axis=0)))
        self.assertLessEqual(shift, .020000001)
        np.testing.assert_array_equal(result[[0,-1]], points[[0,-1]])

    def test_optimized_save_keeps_all_raw_poses_and_reload_verifies_cache(self):
        r = record(archive()); before = copy.deepcopy(r.positions)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'v4.json'
            result = r.save(path, optimize_stairs=True)
            data = json.loads(path.read_text())
            self.assertEqual(data['positions'], before)
            self.assertEqual(data['schema'], 'louti-taught-route-v2')
            np.testing.assert_array_equal(load_replay_route(archive(),path).points, result.points)
            data['prepared_route']['points'][2][0] += .1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, '不一致'):
                load_replay_route(archive(),path)

    def test_default_save_and_legacy_load_do_not_optimize(self):
        r = record(archive())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'v3.json'; result = r.save(path)
            self.assertNotIn('prepared_route', json.loads(path.read_text()))
            self.assertEqual(json.loads(path.read_text())['schema'], 'louti-taught-route-v1')
            np.testing.assert_array_equal(load_replay_route(archive(),path).points, result.points)


if __name__ == '__main__':
    unittest.main()
