"""Saved survey replay keeps travel order and stairs without a floor graph."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.survey_replay import extract_survey_replay


def survey(corners, samples=30, final_yaw=0.):
    corners = np.asarray(corners, dtype=float)
    points = np.concatenate([np.linspace(a, b, samples, endpoint=False)
                             for a, b in zip(corners[:-1], corners[1:])]+[corners[-1:]])
    quaternions = np.tile([0., 0., 0., 1.], (len(points), 1))
    quaternions[-1] = [0., 0., math.sin(final_yaw/2), math.cos(final_yaw/2)]
    return SimpleNamespace(trajectory=points, trajectory_quaternions=quaternions,
                           metadata={'start_body_pose': {'position': points[0].tolist()}})


class SurveyReplayTests(unittest.TestCase):
    def test_stairs_keep_actual_body_xyz_corners_and_final_recorded_yaw(self):
        corners = [[-.209, -.04, -.2], [1., -.04, -.299], [2., -.04, 1.],
                   [2., 1., 1.], [1., 1., 3.46], [1., 2., 3.46]]
        saved = survey(corners, final_yaw=-1.23)
        original = saved.trajectory.copy()
        replay = extract_survey_replay(saved)
        np.testing.assert_array_equal(replay.points[0], original[0])
        np.testing.assert_array_equal(replay.points[-1], original[-1])
        for corner in corners:
            self.assertLess(np.min(np.linalg.norm(replay.points-corner, axis=1)), .021)
        self.assertAlmostEqual(replay.final_yaw, -1.23)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(replay.points, axis=0), axis=1)), .150001)
        np.testing.assert_array_equal(saved.trajectory, original)

    def test_stationary_jitter_and_pause_do_not_become_dwell_points(self):
        saved = survey([[0, 0, .3], [2, 0, .3]])
        rng = np.random.default_rng(5)
        jitter = rng.uniform(-.003, .003, (5000, 3))
        jitter += [0., 0., .3]
        jitter[0] = [0., 0., .3]
        tail = rng.uniform(-.003, .003, (5000, 3))+[2., 0., .3]
        saved.trajectory = np.vstack((jitter, saved.trajectory, tail))
        saved.trajectory_quaternions = np.tile([0., 0., 0., 1.], (len(saved.trajectory), 1))
        replay = extract_survey_replay(saved)
        self.assertLessEqual(len(replay.points), 16)
        self.assertAlmostEqual(replay.length_m, 2., delta=.01)
        np.testing.assert_array_equal(replay.points[-1], tail[-1])

    def test_collinear_out_and_back_is_not_shortcut(self):
        saved = survey([[0, 0, .3], [2, 0, .3], [.4, 0, .3], [3, 0, .3]])
        replay = extract_survey_replay(saved)
        self.assertAlmostEqual(replay.length_m, 6.2)
        self.assertTrue(np.any(np.diff(replay.points[:, 0]) < -.1))
        np.testing.assert_array_equal(saved.trajectory[replay.source_indices],
                                      np.asarray([[0, 0, .3], [2, 0, .3], [.4, 0, .3], [3, 0, .3]]))

    def test_closed_loop_and_self_crossing_preserve_order(self):
        corners = [[0, 0, .3], [1, 1, .3], [-1, 1, .3], [1, -1, .3], [-1, -1, .3], [0, 0, .3]]
        saved = survey(corners)
        replay = extract_survey_replay(saved)
        expected = np.linalg.norm(np.diff(corners, axis=0), axis=1).sum()
        self.assertAlmostEqual(replay.length_m, expected)
        self.assertTrue(np.all(np.diff(replay.source_indices) > 0))
        np.testing.assert_array_equal(replay.points[0], replay.points[-1])
        for corner in corners[1:-1]:
            self.assertLess(np.min(np.linalg.norm(replay.points-corner, axis=1)), .001)

    def test_raw_jump_rejected_before_simplification_even_when_it_returns(self):
        saved = survey([[0, 0, .3], [2, 0, .3]])
        saved.trajectory[10] += [2, 0, 0]
        with self.assertRaisesRegex(ValueError, '断点'):
            extract_survey_replay(saved)

    def test_start_mismatch_invalid_pose_stationary_and_too_large_rejected(self):
        saved = survey([[0, 0, .3], [2, 0, .3]])
        saved.metadata['start_body_pose']['position'] = [.2, 0, .3]
        with self.assertRaisesRegex(ValueError, '起点'):
            extract_survey_replay(saved)
        saved = survey([[0, 0, .3], [2, 0, .3]])
        saved.trajectory_quaternions[3] = [0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, '四元数'):
            extract_survey_replay(saved)
        with self.assertRaisesRegex(ValueError, '行程不足'):
            extract_survey_replay(survey([[0, 0, .3], [.005, 0, .3]]))
        with self.assertRaisesRegex(ValueError, '上限'):
            extract_survey_replay(survey([[0, 0, .3], [2, 0, .3]]), max_points=4)

    def test_final_short_motion_is_preserved_without_truncation(self):
        saved = survey([[0, 0, .3], [1, 0, .3], [1, .04, .3]], final_yaw=math.pi/2)
        replay = extract_survey_replay(saved)
        np.testing.assert_array_equal(replay.points[-1], [1, .04, .3])
        self.assertAlmostEqual(replay.final_yaw, math.pi/2)
        self.assertAlmostEqual(replay.length_m, 1.04)


if __name__ == '__main__':
    unittest.main()
