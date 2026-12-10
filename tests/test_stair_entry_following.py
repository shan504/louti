"""Regression from the operator's actual stair-entry route and stopped traces.

Kinematic checks exercise guidance only; they do not model feet or prove that
the physical Go2 can climb stairs.
"""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower, angle
from louti_bringup.survey_replay import extract_survey_replay

DATA = json.loads((Path(__file__).parent/'fixtures/stair_entry_turn_20261210.json').read_text())


def core():
    return SurveyFollower(DATA['points'], max_speed=.3, corridor=.3, collision_check_enabled=False)


class StairEntryFollowingTests(unittest.TestCase):
    def test_generated_forward_geometry_guides_through_entry_without_turning_back(self):
        source = np.asarray(DATA['points'])
        saved = SimpleNamespace(trajectory=source,
            trajectory_quaternions=np.tile([0., 0., 0., 1.], (len(source), 1)),
            metadata={'start_body_pose': {'position': source[0].tolist()}})
        replay = extract_survey_replay(saved)
        follower = SurveyFollower(replay.points, max_speed=.3, corridor=.3, collision_check_enabled=False)
        follower.started = True
        follower.progress = float(follower.arc[5])
        pose = follower.points[5].copy()
        delta = follower.points[6]-pose
        yaw = math.atan2(delta[1], delta[0])
        for step in range(400):
            result = follower.tick(1.+step*.05, pose, yaw, ObstacleCloud([pose], pose), enabled=True)
            self.assertTrue(result.ready, result.reason)
            self.assertLess(abs(follower.diagnostics['heading_error_rad']), math.pi/4)
            self.assertGreater(result.command[0], 0.)
            yaw = angle(yaw+result.command[2]*.05)
            pose[:2] += result.command[0]*.05*np.array([math.cos(yaw), math.sin(yaw)])
            if pose[0] < 3.98:
                break
        else:
            self.fail('Cleaned stair-entry geometry did not advance to the rising section')

    def test_reported_stop_is_reproduced_by_old_carrot_and_resolved_by_nearby_prefix(self):
        sample = DATA['samples'][-1]
        follower = core()
        follower.progress = float(follower.arc[sample['progress_vertex']])
        follower.started = True
        pose = np.asarray(sample['position'])
        old_target = follower.point(follower.progress+.30)
        delta = old_target[:2]-pose[:2]
        old_error = angle(math.atan2(delta[1], delta[0])-sample['yaw_rad'])
        self.assertAlmostEqual(np.linalg.norm(delta), .04909, places=4)
        self.assertAlmostEqual(math.degrees(old_error), -177.7086, places=3)
        result = follower.tick(1., pose, sample['yaw_rad'], ObstacleCloud([pose], pose), enabled=True)
        self.assertTrue(result.ready, result.reason)
        self.assertIsNone(follower.fault)
        self.assertLess(abs(follower.diagnostics['heading_error_rad']), 2.8)
        self.assertGreater(follower.diagnostics['target_distance_xy_m'], .15)
        # Correct the previous wrong turn toward the actual onward west/north
        # branch, not back toward the already-near eastward wiggle.
        self.assertLess(result.command[2], 0.)
        target = np.asarray(follower.diagnostics['target'])
        self.assertLess(target[0], pose[0])
        self.assertGreater(target[1], pose[1])

    def test_all_reported_near_carrot_samples_keep_the_actual_stair_branch(self):
        for sample in DATA['samples']:
            with self.subTest(sample=sample):
                follower = core()
                original = follower.points.copy()
                follower.started = True
                follower.progress = float(follower.arc[sample['progress_vertex']])
                before = follower.progress
                pose = np.asarray(sample['position'])
                result = follower.tick(1., pose, sample['yaw_rad'], ObstacleCloud([pose], pose), enabled=True)
                self.assertTrue(result.ready, result.reason)
                self.assertLessEqual(follower.progress-before, .70+1e-9)
                self.assertGreater(follower.diagnostics['nearby_prefix_accepted_m'], 0.)
                self.assertGreater(follower.diagnostics['target_distance_xy_m'], .15)
                # Recover the flat entry pocket without declaring the rising
                # stair trajectory already climbed.
                self.assertLess(follower.progress, follower.arc[14])
                np.testing.assert_array_equal(follower.points, original)

    def test_flat_entry_guidance_reaches_the_upward_branch_without_chasing_wiggle(self):
        follower = core()
        follower.started = True
        follower.progress = float(follower.arc[5])
        pose = follower.points[5].copy()
        delta = follower.points[6]-pose
        yaw = math.atan2(delta[1], delta[0])
        for step in range(400):
            result = follower.tick(1.+step*.05, pose, yaw, ObstacleCloud([pose], pose), enabled=True)
            self.assertTrue(result.ready, result.reason)
            yaw = angle(yaw+result.command[2]*.05)
            pose[:2] += result.command[0]*.05*np.array([math.cos(yaw), math.sin(yaw)])
            if follower.progress >= follower.arc[14]-.03:
                break
        else:
            self.fail('The flat stair-entry pocket still traps guidance')
        self.assertLess(pose[0], 4.1)
        self.assertGreater(pose[1], 11.5)

    def test_prefix_stops_at_first_exit_and_does_not_skip_returning_loop(self):
        points = [[0.,0.,.4],[.1,0.,.4],[.4,0.,.4],[.1,0.,.4],
                  [.05,.05,.4],[.4,.05,.4],[.7,.05,.4]]
        follower = SurveyFollower(points, corridor=.3)
        self.assertAlmostEqual(follower.nearby_prefix(np.array(points[0]), 0.), .1)

    def test_prefix_cannot_consume_a_stair_riser_or_another_floor(self):
        points = [[0.,0.,.4],[.04,0.,.43],[.04,0.,.60],[.1,0.,.65],[.5,0.,.8],[.9,0.,1.]]
        follower = SurveyFollower(points, corridor=.3)
        self.assertAlmostEqual(follower.nearby_prefix(np.array(points[0]), 0.), follower.arc[1])
        self.assertEqual(follower.nearby_prefix(np.array([0.,0.,3.4]), 0.), 0.)

    def test_preflight_never_consumes_progress(self):
        follower = core()
        sample = DATA['samples'][0]
        follower.progress = float(follower.arc[6])
        follower.started = True
        before = follower.progress
        pose = np.asarray(sample['position'])
        follower.tick(1., pose, sample['yaw_rad'], ObstacleCloud([pose], pose), enabled=False)
        self.assertEqual(follower.progress, before)

    def test_landing_reversal_turns_without_fault_or_skipping_route(self):
        points = [[0.,0.,1.4],[.3,0.,1.4],[.6,0.,1.4],
                  [.3,0.,1.4],[0.,0.,1.4],[-.3,0.,1.6]]
        follower = SurveyFollower(points, collision_check_enabled=False)
        follower.progress = float(follower.arc[2])
        follower.started = True
        pose, yaw = follower.points[2].copy(), 0.
        cloud = ObstacleCloud([pose], pose)
        for step in range(250):
            result = follower.tick(1.+step*.05, pose, yaw, cloud, enabled=True)
            self.assertTrue(result.ready, result.reason)
            self.assertIsNone(follower.fault)
            self.assertAlmostEqual(follower.progress, follower.arc[2])
            self.assertFalse(result.completed)
            if result.command[0] > 0.:
                break
            self.assertEqual(result.command[:2], (0., 0.))
            self.assertGreater(result.command[2], 0.)
            yaw = angle(yaw+result.command[2]*.05)
        else:
            self.fail('Landing reversal never resumed forward motion')
        self.assertLess(abs(angle(math.pi-yaw)), .6)


if __name__ == '__main__':
    unittest.main()
