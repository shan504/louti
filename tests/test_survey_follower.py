"""Continuous replay, ordered loop progress and live body obstacle regressions."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower
from louti_bringup.replay_follower import cloud_xyz
from louti_bringup.configuration import motion_profile
from louti_bringup.safety import SafetyGate, Limits


def clear_cloud(origin=(0., 0., .4)):
    return ObstacleCloud(np.array([[x, y, 0.] for x in np.arange(-1., 3., .08)
                                  for y in np.arange(-1., 1., .08)]), origin)


class SurveyFollowerTests(unittest.TestCase):
    def test_small_positive_and_negative_heading_errors_both_allow_cruise(self):
        route = np.column_stack((np.linspace(0., 3., 31), np.zeros(31), np.full(31, .4)))
        cloud = clear_cloud()
        core = SurveyFollower(route, max_speed=.3, collision_check_enabled=False)
        gate = SafetyGate(Limits(max_vx=.3))
        for name in gate.SENSOR_NAMES:
            gate.update_sensor(name, 10., True)
        gate.update_command(10., 0., 0., 0.)
        self.assertTrue(gate.arm(10.)[0])
        # Ramp up, then sweep through small errors in both directions without
        # resetting the follower or gate, including +/-1.1, 2.1 and 3.1 degrees.
        degrees = [0.]*100 + [i/10 for i in range(-150, 151)]
        for i, value in enumerate(degrees, 1):
            now = 10.+i*.05
            result = core.tick(now, route[0], math.radians(value), cloud, enabled=True)
            for name in gate.SENSOR_NAMES:
                gate.update_sensor(name, now, True)
            gate.update_command(now, *result.command)
            actuation = gate.step(now)
            with self.subTest(degrees=value, tick=i):
                self.assertTrue(result.ready)
                self.assertTrue(gate.armed)
                self.assertEqual(actuation.kind, 'move')
                if i > 100:
                    self.assertGreater(result.command[0], .27)
                    self.assertGreater(actuation.vx, .27)
                    if value:
                        self.assertLess(result.command[2]*value, 0.)

    def test_supervised_mode_skips_body_and_route_collision_without_auto_enabling(self):
        route = np.column_stack((np.linspace(0., 3., 31), np.zeros(31), np.full(31, .4)))
        cloud = ObstacleCloud([[.1, 0., .4]], route[0])
        cloud.clear = Mock(side_effect=AssertionError('Supervised mode must not run collision checks'))
        core = SurveyFollower(route, max_speed=.3, collision_check_enabled=False)
        result = core.tick(1., route[0], 0., cloud, enabled=False)
        self.assertTrue(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))
        for i in range(1, 41):
            result = core.tick(1.+i*.05, route[0], 0., cloud, enabled=True)
        self.assertTrue(result.ready)
        self.assertAlmostEqual(result.command[0], .3)
        self.assertFalse(core.diagnostics['collision_check_enabled'])
        cloud.clear.assert_not_called()
        result = core.tick(3.05, route[0], 0., cloud, enabled=False)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_supervised_mode_retains_localization_corridor_clock_and_end_stop(self):
        route = np.array([[0., 0., .4], [.2, 0., .4], [.4, 0., .4]])
        for failure in ('unhealthy', 'corridor', 'clock'):
            core = SurveyFollower(route, collision_check_enabled=False)
            self.assertTrue(core.tick(1., route[0], 0., clear_cloud(), enabled=True).ready)
            t = 1.4 if failure == 'clock' else 1.05
            pose = [0., 1., .4] if failure == 'corridor' else route[0]
            result = core.tick(t, pose, 0., clear_cloud(), enabled=True, healthy=failure != 'unhealthy')
            self.assertFalse(result.ready, failure)
            self.assertEqual(result.command, (0., 0., 0.))
            self.assertIsNotNone(core.fault)
        core = SurveyFollower(route, collision_check_enabled=False)
        for i in range(9):
            result = core.tick(1.+i*.05, [i*.05, 0., .4], 0., clear_cloud(), enabled=True)
        self.assertTrue(result.completed)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_collision_mode_requires_boolean(self):
        route = [[0., 0., .4], [.3, 0., .4]]
        for value in (0, 1, 'false', None):
            with self.assertRaises(ValueError):
                SurveyFollower(route, collision_check_enabled=value)

    def test_replay_thirty_cm_per_second_reaches_gate_and_deviation_is_allowed(self):
        cfg = motion_profile({'max_vx':.2, 'corridor_radius_m':.2}, 'replay')
        route = np.column_stack((np.linspace(0., 3., 31), np.zeros(31), np.full(31, .4)))
        core = SurveyFollower(route, max_speed=cfg['max_vx'], corridor=cfg['corridor_radius_m'])
        gate = SafetyGate(Limits(max_vx=cfg['max_vx']))
        def refresh(t):
            for name in gate.SENSOR_NAMES:
                gate.update_sensor(name, t, True)
        refresh(1.)
        gate.update_command(1., 0., 0., 0.)
        self.assertTrue(gate.arm(1.)[0])
        cloud = clear_cloud()
        for i in range(1, 101):
            t = 1.+i*.05
            result = core.tick(t, route[0], 0., cloud, enabled=True)
            refresh(t)
            gate.update_command(t, *result.command)
            actuation = gate.step(t)
        self.assertAlmostEqual(result.command[0], .3)
        self.assertAlmostEqual(actuation.vx, .3)
        # Tracking can correct a 35 cm lateral error without jumping route order.
        core = SurveyFollower(route, corridor=cfg['corridor_radius_m'])
        result = core.tick(1., [0., .35, .4], 0., clear_cloud(), enabled=True)
        self.assertTrue(result.ready, result.reason)
        self.assertEqual(core.progress, 0.)
        self.assertLess(result.command[2], 0.)
        result = core.tick(1.05, [0., .41, .4], 0., clear_cloud(), enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))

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
        self.assertTrue(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))
        self.assertIn('孤立飘点', result.reason)
        # The same thin obstacle in a distinct scan is NOT filtered away.
        next_scan = ObstacleCloud(np.array([[.28, 0., .4], [1., 1., 0.]]), points[0])
        result = follower.tick(1.25, points[0], 0., next_scan, enabled=True)
        self.assertFalse(result.ready)
        self.assertIn('障碍', result.reason)
        result = follower.tick(1.30, points[0], 0., clear_cloud(), enabled=True)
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
                first = follower.tick(1.05, points[0], 0., ObstacleCloud(wall, points[0]), enabled=True)
                self.assertEqual(first.command, (0., 0., 0.))
                blocked = follower.tick(1.25, points[0], 0., ObstacleCloud(wall, points[0]), enabled=True)
                self.assertFalse(blocked.ready)

    def test_single_frame_speckle_holds_zero_then_fresh_clear_scan_releases(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        follower.tick(1., points[0], 0., clear_cloud(), enabled=True)
        speckle = ObstacleCloud(np.array([[.28, 0., .4]]), points[0], snapshot_id=10.)
        for t in (1.05, 1.10, 1.15, 1.20):
            result = follower.tick(t, points[0], 0., speckle, enabled=True)
            self.assertTrue(result.ready)
            self.assertEqual(result.command, (0., 0., 0.))
            self.assertIsNone(follower.fault)
        result = follower.tick(1.25, points[0], 0., clear_cloud(), enabled=True)
        self.assertTrue(result.ready)
        self.assertGreater(result.command[0], 0.)
        self.assertEqual(follower.transient_clouds_filtered, 1)

    def test_dense_obstacle_inside_thirty_cm_band_is_never_cleared(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        cloud = ObstacleCloud(np.array([[.27+i*.002, 0., .4] for i in range(9)]), points[0])
        follower = SurveyFollower(points)
        result = follower.tick(1., points[0], 0., cloud, enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))
        self.assertIn('前+0.27m', result.reason)
        detail = follower.diagnostics['obstacle']
        self.assertEqual(detail['hit_count'], 9)
        self.assertFalse(detail['sparse_in_route_band'])
        self.assertEqual(detail['cluster_sizes_capped_at_9'], [9]*9)

    def test_eight_point_cluster_only_releases_after_a_new_clear_scan(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        for repeated in (False, True):
            with self.subTest(repeated=repeated):
                follower = SurveyFollower(points)
                cluster = np.array([[.27+i*.002, 0., .4] for i in range(8)])
                first = follower.tick(1., points[0], 0.,
                    ObstacleCloud(cluster, points[0], snapshot_id=10.), enabled=True)
                self.assertTrue(first.ready)
                self.assertEqual(first.command, (0., 0., 0.))
                self.assertEqual(follower.diagnostics['obstacle']['cluster_sizes_capped_at_9'], [8]*8)
                next_cloud = (ObstacleCloud(cluster, points[0], snapshot_id=10.1)
                              if repeated else clear_cloud())
                second = follower.tick(1.1, points[0], 0., next_cloud, enabled=True)
                if repeated:
                    self.assertFalse(second.ready)
                    self.assertEqual(second.command, (0., 0., 0.))
                else:
                    self.assertTrue(second.ready)
                    self.assertGreater(second.command[0], 0.)

    def test_long_thin_connected_object_is_not_misclassified_as_eight_point_noise(self):
        points = np.array([[.05*i, 0., .4] for i in range(15)])
        cloud = ObstacleCloud(points, [0., 0., .4])
        for i in (0, 14, 7):
            self.assertEqual(cloud.cluster_size(i), 9)

    def test_clear_recheck_of_same_stamp_cannot_release_pending_noise(self):
        route = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(route)
        follower.tick(1., route[0], 0., ObstacleCloud([[.28, 0., .4]], route[0], 10.), enabled=True)
        cloud = clear_cloud()
        cloud.snapshot_id = 10.
        result = follower.tick(1.1, route[0], 0., cloud, enabled=True)
        self.assertEqual(result.command, (0., 0., 0.))
        result = follower.tick(1.2, route[0], 0., cloud, enabled=True, healthy=False)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))

    def test_sparse_confirmation_is_bounded_and_stale_snapshot_cannot_release(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        blocked = ObstacleCloud(np.array([[.28, 0., .4]]), points[0], snapshot_id=10.)
        for i in range(14):
            result = follower.tick(1.+i*.05, points[0], 0., blocked, enabled=True)
            self.assertEqual(result.command, (0., 0., 0.))
        self.assertFalse(result.ready)
        self.assertIsNotNone(follower.fault)

    def test_different_wrapper_with_same_source_stamp_is_not_a_second_scan(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        for i in range(4):
            cloud = ObstacleCloud(np.array([[.28, 0., .4]]), points[0], snapshot_id=10.)
            result = follower.tick(1.+i*.05, points[0], 0., cloud, enabled=True)
            self.assertTrue(result.ready)
            self.assertEqual(result.command, (0., 0., 0.))
        cloud = ObstacleCloud(np.array([[.28, 0., .4]]), points[0], snapshot_id=10.1)
        self.assertFalse(follower.tick(1.2, points[0], 0., cloud, enabled=True).ready)

    def test_clear_scan_after_confirmation_deadline_does_not_release(self):
        route = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(route)
        cloud = ObstacleCloud([[.28, 0., .4]], route[0], 10.)
        for t in (1., 1.2, 1.4, 1.5):
            result = follower.tick(t, route[0], 0., cloud, enabled=True)
            self.assertTrue(result.ready)
        result = follower.tick(1.65, route[0], 0., clear_cloud(), enabled=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))
        self.assertIn('确认超时', result.reason)

    def test_equal_xy_higher_stair_branch_cannot_erase_lower_obstacle(self):
        cloud = ObstacleCloud(np.array([[.1, 0., .3]]), [0., 0., .4])
        probes = np.array([[.1, 0., .4]])
        ground_path = np.array([[0., 0., .4], [.2, 0., .4], [.2, 0., .8], [0., 0., .8]])
        self.assertFalse(cloud.clear(probes, .24, .4, ground_path))

    def test_half_turn_rotates_then_resumes_forward_without_fault(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        for initial_yaw in (math.pi, math.pi-.01, -math.pi+.01):
            with self.subTest(initial_yaw=initial_yaw):
                follower = SurveyFollower(points)
                yaw = initial_yaw
                for step in range(250):
                    result = follower.tick(1.+step*.05, points[0], yaw,
                                           clear_cloud(), enabled=True)
                    self.assertTrue(result.ready, result.reason)
                    self.assertIsNone(follower.fault)
                    self.assertLessEqual(abs(result.command[2]), follower.max_yaw)
                    if result.command[0] > 0.:
                        break
                    self.assertEqual(result.command[:2], (0., 0.))
                    self.assertNotEqual(result.command[2], 0.)
                    yaw += result.command[2]*.05
                else:
                    self.fail('Half-turn never resumed forward motion')
                self.assertLess(abs(yaw), .6)
                self.assertEqual(follower.progress, 0.)

    def test_half_turn_preflight_does_not_move_or_consume_route(self):
        points = np.array([[0, 0, .4], [.3, 0, .4], [.6, 0, .4]], dtype=float)
        follower = SurveyFollower(points)
        result = follower.tick(1., points[0], math.pi, clear_cloud(), enabled=False)
        self.assertTrue(result.ready)
        self.assertEqual(result.command, (0., 0., 0.))
        self.assertEqual(follower.progress, 0.)
        self.assertFalse(follower.started)

    def test_discontinuous_route_is_rejected(self):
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
