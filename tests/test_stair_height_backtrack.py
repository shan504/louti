"""Reported stair backtrack regression; geometry/guidance only, no hardware."""
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower, angle
from louti_bringup.survey_replay import extract_survey_replay, _forward_local_backtracks
from louti_bringup.taught_route import SCHEMA, load_replay_route

DATA = json.loads((Path(__file__).parent/'fixtures/stair_midflight_backtrack_20261210.json').read_text())
POINTS = np.asarray(DATA['points'])


def saved(points):
    return SimpleNamespace(trajectory=points.copy(),
        trajectory_quaternions=np.tile([0., 0., 0., 1.], (len(points), 1)),
        metadata={'start_body_pose': {'position': points[0].tolist(),
                                      'orientation': [0., 0., 0., 1.]}},
        map_id='stair-height-fixture')


def at_reported_pose(points):
    sample = DATA['sample']
    follower = SurveyFollower(points, max_speed=.3, corridor=.4, collision_check_enabled=False)
    follower.progress = sample['progress_m']-DATA['start_arc_m']
    follower.started = True
    pose = np.asarray(sample['position'])
    result = follower.tick(1., pose, sample['yaw_rad'], ObstacleCloud([pose], pose), enabled=True)
    return follower, result


class StairHeightBacktrackTests(unittest.TestCase):
    def test_exact_reported_rear_target_reproduced_then_replaced_with_forward_target(self):
        old, stuck = at_reported_pose(POINTS)
        self.assertEqual(stuck.command, (0., 0., -.35))
        self.assertAlmostEqual(old.diagnostics['heading_error_rad'],
                               DATA['sample']['heading_error_rad'], delta=.002)
        np.testing.assert_allclose(old.diagnostics['target'], DATA['sample']['target'], atol=.001)
        replay = extract_survey_replay(saved(POINTS))
        follower, moving = at_reported_pose(replay.points)
        self.assertEqual(replay.small_backtracks_removed, 1)
        self.assertTrue(moving.ready, moving.reason)
        self.assertGreater(moving.command[0], 0.)
        self.assertLess(abs(follower.diagnostics['heading_error_rad']), math.radians(15))
        self.assertGreater(follower.diagnostics['target'][1], DATA['sample']['position'][1])
        # Cleanup changes route preparation, not the follower's progress or guards.
        self.assertAlmostEqual(follower.progress, old.progress)
        self.assertEqual(follower.diagnostics['nearby_prefix_accepted_m'], 0.)

    def test_only_reverse_pocket_is_replaced_and_outside_geometry_is_exact(self):
        original = POINTS.copy()
        cleaned, count = _forward_local_backtracks(POINTS)
        expected = np.vstack((POINTS[:12], POINTS[18:]))
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(cleaned, expected)
        np.testing.assert_array_equal(POINTS, original)
        self.assertTrue(np.all(np.diff(cleaned[9:16, 1]) > 0.))
        # Entrance/exit heights are measured values, never forced onto a floor.
        np.testing.assert_array_equal(cleaned[[11, 12]], POINTS[[11, 18]])
        replay = extract_survey_replay(saved(POINTS))
        self.assertAlmostEqual(replay.length_before_cleanup_m-replay.length_m, .50078, places=4)
        self.assertLessEqual(np.linalg.norm(np.diff(replay.points, axis=0), axis=1).max(), .150001)

    def test_existing_named_route_is_regenerated_without_overwriting_record(self):
        archive = saved(POINTS)
        record = dict(schema=SCHEMA, frame='louti_map', map_id=archive.map_id,
            complete=True, session_id='recorded-session', positions=POINTS.tolist(),
            orientations=archive.trajectory_quaternions.tolist(),
            source_stamps=(100.+np.arange(len(POINTS))*.1).tolist())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'stairs_v3.json'
            path.write_text(json.dumps(record))
            before = path.read_bytes()
            replay = load_replay_route(archive, path)
            self.assertEqual(replay.small_backtracks_removed, 1)
            self.assertEqual(path.read_bytes(), before)
            _, result = at_reported_pose(replay.points)
            self.assertGreater(result.command[0], 0.)

    def test_local_direction_does_not_depend_on_global_xy_sign_or_up_vs_down(self):
        for yaw in (0., math.pi/2, math.pi, -1.2):
            for vertical in (1., -1.):
                with self.subTest(yaw=yaw, vertical=vertical):
                    c, s = math.cos(yaw), math.sin(yaw)
                    rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,vertical]])
                    points = POINTS @ rotation.T + [12., -15., 3.]
                    cleaned, count = _forward_local_backtracks(points)
                    self.assertEqual(count, 1)
                    np.testing.assert_allclose(cleaned, np.vstack((points[:12], points[18:])))

    def test_real_monotone_riser_and_different_height_rejoin_are_preserved(self):
        for height in (.10, .17, .30):
            points = POINTS.copy()
            points[12:19, 2] = np.linspace(points[11, 2]+height/7, points[11, 2]+height, 7)
            points[19:, 2] = points[18, 2]+np.arange(1, len(points)-18)*.04
            cleaned, count = _forward_local_backtracks(points)
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(cleaned, points)

    def test_wide_detour_or_large_vertical_excursion_not_shortcut(self):
        for kind in ('lateral', 'height'):
            points = POINTS.copy()
            if kind == 'lateral':
                points[12:18, 0] += .20
            else:
                points[12:14, 2] += .10
            cleaned, count = _forward_local_backtracks(points)
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(cleaned, points)

    def test_first_invalid_rejoin_cannot_search_later_for_a_shortcut(self):
        points = POINTS.copy()
        points[18, 0] += .20
        cleaned, count = _forward_local_backtracks(points)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(cleaned, points)

    def test_no_rejoin_and_actual_landing_return_keep_order(self):
        for points in (
            POINTS[:18],
            np.array([[0.,0.,1.],[0.,.2,1.1],[0.,.4,1.2],
                      [.15,.4,1.2],[.3,.4,1.2],[.3,.2,1.3],[.3,0.,1.4]])
        ):
            cleaned, count = _forward_local_backtracks(points)
            self.assertEqual(count, 0)
            np.testing.assert_array_equal(cleaned, points)

    def test_guidance_passes_cleaned_section_without_reverse_carrot(self):
        replay = extract_survey_replay(saved(POINTS))
        follower, _ = at_reported_pose(replay.points)
        pose = np.asarray(DATA['sample']['position']).copy()
        yaw = DATA['sample']['yaw_rad']
        for step in range(1, 501):
            result = follower.tick(1.+step*.05, pose, yaw, ObstacleCloud([pose], pose), enabled=True)
            self.assertTrue(result.ready, result.reason)
            self.assertLess(abs(follower.diagnostics['heading_error_rad']), math.pi/2)
            yaw = angle(yaw+result.command[2]*.05)
            pose[:2] += result.command[0]*.05*np.array([math.cos(yaw), math.sin(yaw)])
            # Ideal height following solely to test guidance; not a stair/foot simulation.
            pose[2] = np.interp(pose[1], replay.points[:-1, 1], replay.points[:-1, 2])
            if pose[1] >= 13.25:
                break
        else:
            self.fail('Guidance did not leave the measured stair backtrack')


if __name__ == '__main__':
    unittest.main()
