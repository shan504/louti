"""Continuous replay, ordered loop progress and live body obstacle regressions."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower
from louti_bringup.replay_follower import cloud_xyz


def clear_cloud(origin=(0., 0., .4)):
    return ObstacleCloud(np.array([[x, y, 0.] for x in np.arange(-1., 3., .08)
                                  for y in np.arange(-1., 1., .08)]), origin)


class SurveyFollowerTests(unittest.TestCase):
    def test_disabled_preflight_zero_then_continuous_motion_and_final_stop(self):
        points = np.column_stack((np.linspace(0., 1., 11), np.zeros(11), np.full(11, .4)))
        follower, cloud = SurveyFollower(points), clear_cloud()
        ready = follower.tick(10., points[0], 0., cloud, enabled=False)
        self.assertTrue(ready.ready)
        self.assertEqual(ready.command, (0., 0., 0.))
        for index, x in enumerate(np.arange(0., .91, .01), 1):
            result = follower.tick(10.+index*.05, [x, 0., .4], 0., cloud, enabled=True)
            self.assertTrue(result.ready, result.reason)
            self.assertGreater(result.command[0], 0., f'Intermediate stop at {x}')
            self.assertFalse(result.completed)
        result = follower.tick(10.+92*.05, [.93, 0., .4], 0., cloud, enabled=True)
        self.assertTrue(result.completed)
        self.assertTrue(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_loop_endpoint_equal_start_does_not_skip_order_or_complete(self):
        points = np.array([[0, 0, .4], [.2, 0, .4], [.4, 0, .4], [.4, .2, .4],
                           [.2, .2, .4], [0, .2, .4], [0, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        result = follower.tick(1., points[0], 0., clear_cloud(), enabled=True)
        self.assertFalse(result.completed)
        self.assertLess(result.progress_m, .1)
        self.assertGreater(result.command[0], 0.)
        for index in range(1, 6):
            result = follower.tick(1.+index*.05, points[0], 0., clear_cloud(), enabled=True)
        self.assertLess(result.progress_m, .1)
        self.assertFalse(result.completed)

    def test_wrong_floor_cannot_match_same_xy_route(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        result = SurveyFollower(points).tick(1., [0, 0, 3.4], 0., clear_cloud(), enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_obstacle_stop_latches_and_does_not_resume_when_obstacle_disappears(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        self.assertTrue(follower.tick(1., points[0], 0., clear_cloud(), enabled=False).ready)
        blocked = ObstacleCloud(np.array([[.28, 0., .4], [1., 1., 0.]]), points[0])
        result = follower.tick(1.05, points[0], 0., blocked, enabled=True)
        self.assertFalse(result.ready)
        self.assertIn('障碍', result.reason)
        result = follower.tick(1.10, points[0], 0., clear_cloud(), enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_stale_inputs_and_scheduling_gap_latch_zero(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        for stale in (True, False):
            with self.subTest(stale=stale):
                follower = SurveyFollower(points)
                follower.tick(1., points[0], 0., clear_cloud(), enabled=True)
                result = follower.tick(1.05 if stale else 1.5, points[0], 0., clear_cloud(),
                                       enabled=True, healthy=not stale)
                self.assertFalse(result.ready)
                result = follower.tick(1.55, points[0], 0., clear_cloud(), enabled=True)
                self.assertFalse(result.ready)
                self.assertEqual(result.command, (0., 0., 0.))

    def test_recorded_stair_terrain_is_excluded_but_wall_above_it_still_blocks(self):
        x = np.linspace(0., 1.4, 71)
        ground = .17*np.floor((x+1e-8)/.28)
        # Body raises before each tread; both observed clearances seen on the
        # robot (.294 / .26 m) are below the configured .40 m standing value.
        for clearance in (.294, .26):
            with self.subTest(clearance=clearance):
                elevated = np.maximum.accumulate(ground)
                points = np.column_stack((x, np.zeros(len(x)), elevated+clearance))
                # Recorded transitions are dense diagonal stair samples; no
                # vertical or floor-flattening replacement is manufactured.
                cloud_points = np.array([[xx, yy, zz] for xx, zz in zip(x, ground)
                                         for yy in np.arange(-.3, .31, .04)])
                cloud = ObstacleCloud(cloud_points, points[0])
                follower = SurveyFollower(points, body_height=.4)
                result = follower.tick(1., points[0], 0., cloud, enabled=False)
                self.assertTrue(result.ready, result.reason)
                wall = np.vstack((cloud_points, [.3, 0., .17+.30]))
                blocked = follower.tick(1.05, points[0], 0., ObstacleCloud(wall, points[0]), enabled=True)
                self.assertFalse(blocked.ready)

    def test_equal_xy_higher_stair_branch_cannot_erase_lower_obstacle(self):
        cloud = ObstacleCloud(np.array([[.1, 0., .3]]), [0., 0., .4])
        probes = np.array([[.1, 0., .4]])
        ground_path = np.array([[0., 0., .4], [.2, 0., .4], [.2, 0., .8], [0., 0., .8]])
        self.assertFalse(cloud.clear(probes, .24, .4, ground_path))

    def test_near_half_turn_and_discontinuous_route_are_rejected(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        result = SurveyFollower(points).tick(1., points[0], math.pi, clear_cloud(), enabled=True)
        self.assertFalse(result.ready)
        self.assertIn('180', result.reason)
        self.assertEqual(result.command, (0., 0., 0.))
        with self.assertRaisesRegex(ValueError, '中断'):
            SurveyFollower(np.array([[0, 0, .4], [1., 0., .4]]))

    def test_cloud_decoder_preserves_all_points_and_row_padding(self):
        data = bytearray(64)
        wanted = np.array([[.1, .2, .3], [.4, .5, .6], [.7, .8, .9], [1., 1.1, 1.2]], dtype='>f4')
        for row in range(2):
            for column in range(2):
                offset = row*32+column*12
                data[offset:offset+12] = wanted[row*2+column].tobytes()
        msg = SimpleNamespace(width=2, height=2, point_step=12, row_step=32, data=data,
            is_bigendian=True, fields=[SimpleNamespace(name=name, offset=index*4, count=1, datatype=7)
                                      for index, name in enumerate(('x', 'y', 'z'))])
        np.testing.assert_allclose(cloud_xyz(msg), wanted)
        msg.data = data[:-1]
        with self.assertRaises(ValueError):
            cloud_xyz(msg)


if __name__ == '__main__':
    unittest.main()
