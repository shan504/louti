"""Only the operator-reviewed stairs_v3 pocket may change from 9855c21.

The real supplied fragment is padded with synthetic straight segments solely
to exercise its reported full-route arc positions. No hardware is simulated.
"""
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
from louti_bringup.route_repairs import (apply_reviewed_route_repair,
    BASELINE_LENGTH_M, PATCH_START_M, PATCH_END_M)
from louti_bringup.survey_follower import ObstacleCloud, SurveyFollower
from louti_bringup.survey_replay import extract_survey_replay
from louti_bringup.taught_route import SCHEMA, load_replay_route

DATA = json.loads((Path(__file__).parent/'fixtures/stair_midflight_backtrack_20261210.json').read_text())


def route_source():
    fragment = np.asarray(DATA['points'])
    before = DATA['start_arc_m']
    prefix = np.linspace(fragment[0]-[0., before, 0.], fragment[0],
                         int(math.ceil(before/.1)), endpoint=False)
    remaining = BASELINE_LENGTH_M-before-np.linalg.norm(np.diff(fragment, axis=0), axis=1).sum()
    direction = fragment[-1]-fragment[-2]
    direction /= np.linalg.norm(direction)
    suffix = np.linspace(fragment[-1], fragment[-1]+remaining*direction,
                         int(math.ceil(remaining/.1))+1)[1:]
    return np.vstack((prefix, fragment, suffix))


def archive(points):
    return SimpleNamespace(trajectory=points.copy(), map_id='reviewed-test-map',
        trajectory_quaternions=np.tile([0.,0.,0.,1.], (len(points),1)),
        metadata={'start_body_pose': {'position': points[0].tolist(),
                                      'orientation': [0.,0.,0.,1.]}})


def baseline():
    return extract_survey_replay(archive(route_source()))


def controller_at_reported_pose(points, enabled=True):
    sample = DATA['sample']
    follower = SurveyFollower(points, max_speed=.3, corridor=.4, collision_check_enabled=False)
    follower.progress = sample['progress_m']
    follower.started = True
    pose = np.asarray(sample['position'])
    result = follower.tick(1., pose, sample['yaw_rad'], ObstacleCloud([pose], pose), enabled=enabled)
    return follower, result


class ReviewedRouteRepairTests(unittest.TestCase):
    def test_reported_stop_reproduced_and_only_selected_patch_restores_forward_output(self):
        original = baseline()
        old, stuck = controller_at_reported_pose(original.points)
        self.assertEqual(stuck.command, (0.,0.,-.35))
        self.assertAlmostEqual(old.diagnostics['heading_error_rad'], DATA['sample']['heading_error_rad'], delta=.01)
        repaired = apply_reviewed_route_repair(original, 'stairs_v3')
        follower, result = controller_at_reported_pose(repaired.points)
        self.assertTrue(result.ready, result.reason)
        self.assertGreater(result.command[0], 0.)
        self.assertLess(abs(follower.diagnostics['heading_error_rad']), math.radians(15))
        self.assertGreater(follower.diagnostics['target'][1], DATA['sample']['position'][1])
        self.assertAlmostEqual(follower.progress, old.progress)

    def test_all_points_before_and_after_patch_are_bit_identical(self):
        original = baseline()
        saved = original.points.copy()
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(saved,axis=0),axis=1))]
        first, last = [int(np.argmin(abs(arc-s))) for s in (PATCH_START_M, PATCH_END_M)]
        repaired = apply_reviewed_route_repair(original, 'stairs_v3')
        np.testing.assert_array_equal(repaired.points[:first+1], saved[:first+1])
        np.testing.assert_array_equal(repaired.points[first+1:], saved[last:])
        np.testing.assert_array_equal(original.points, saved)
        np.testing.assert_array_equal(repaired.points[[0,-1]], original.points[[0,-1]])
        self.assertEqual(repaired.final_yaw, original.final_yaw)
        self.assertEqual(repaired.length_before_cleanup_m, original.length_before_cleanup_m)
        self.assertEqual(repaired.small_backtracks_removed, original.small_backtracks_removed+1)
        self.assertAlmostEqual(original.length_m-repaired.length_m, .5008, delta=.002)

    def test_matching_geometry_under_other_route_name_is_not_changed(self):
        original = baseline()
        for name in ('stairs_v2', 'stairs_v4', 'survey', ''):
            self.assertIs(apply_reviewed_route_repair(original, name), original)

    def test_global_height_backtrack_cleanup_was_reverted(self):
        original = extract_survey_replay(archive(np.asarray(DATA['points'])))
        self.assertEqual(original.small_backtracks_removed, 0)
        self.assertAlmostEqual(original.length_m, 2.25008355, places=6)

    def test_rigid_frame_change_passes_without_editing_any_other_point(self):
        original = baseline()
        # The actual saved route is in map coordinates; the supplied trace was
        # in an execution world frame. Translation and 3-D rotation may differ.
        c, s = math.cos(.2), math.sin(.2)
        rz = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        rx = np.array([[1.,0,0],[0,c,-s],[0,s,c]])
        rotation = rz @ rx
        from dataclasses import replace
        transformed = replace(original, points=original.points @ rotation.T+[20.,-3.,4.])
        expected = apply_reviewed_route_repair(original,'stairs_v3').points @ rotation.T+[20.,-3.,4.]
        actual = apply_reviewed_route_repair(transformed,'stairs_v3')
        np.testing.assert_allclose(actual.points, expected, atol=1e-12)

    def test_changed_recording_or_shifted_pocket_is_rejected_not_searched_elsewhere(self):
        from dataclasses import replace
        original = baseline()
        wrong_length = original.points.copy()
        wrong_length[-1] += [1.,0,0]
        with self.assertRaisesRegex(ValueError,'基线长度'):
            apply_reviewed_route_repair(replace(original,points=wrong_length),'stairs_v3')
        # Same total geometry shifted in route order must not activate the patch.
        shifted = np.roll(original.points, 1, axis=0)
        with self.assertRaises(ValueError):
            apply_reviewed_route_repair(replace(original,points=shifted),'stairs_v3')
        # Double application does not consume a different pocket.
        repaired = apply_reviewed_route_repair(original,'stairs_v3')
        with self.assertRaisesRegex(ValueError,'基线长度'):
            apply_reviewed_route_repair(repaired,'stairs_v3')

    def test_same_length_straight_route_fails_shape_check(self):
        from dataclasses import replace
        original = baseline()
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(original.points,axis=0),axis=1))]
        straight = np.column_stack((arc, np.zeros((len(arc),2))))
        with self.assertRaisesRegex(ValueError,'局部形状'):
            apply_reviewed_route_repair(replace(original,points=straight),'stairs_v3')

    def test_named_load_rebuilds_patch_but_never_changes_raw_saved_file(self):
        points = route_source()
        m = archive(points)
        record = dict(schema=SCHEMA,frame='louti_map',map_id=m.map_id,
            complete=True,session_id='recorded-session',positions=points.tolist(),
            orientations=m.trajectory_quaternions.tolist(),
            source_stamps=(100.+np.arange(len(points))*.1).tolist())
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'stairs_v3.json'
            p.write_text(json.dumps(record))
            before = p.read_bytes()
            patched = load_replay_route(m,p)
            self.assertEqual(p.read_bytes(),before)
            self.assertGreater(controller_at_reported_pose(patched.points)[1].command[0],0.)
            q = Path(folder)/'stairs_v4.json'
            q.write_bytes(before)
            untouched = load_replay_route(m,q)
            np.testing.assert_array_equal(untouched.points,extract_survey_replay(m).points)
            np.testing.assert_array_equal(load_replay_route(m).points,untouched.points)

    def test_preflight_stays_disarmed(self):
        patched = apply_reviewed_route_repair(baseline(),'stairs_v3')
        follower,result = controller_at_reported_pose(patched.points,enabled=False)
        self.assertEqual(result.command,(0.,0.,0.))
        self.assertEqual(follower.progress,DATA['sample']['progress_m'])


if __name__ == '__main__':
    unittest.main()
