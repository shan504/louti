"""Synthetic full-SE3 registration/epoch tests; no ROS or real actuation."""
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.geometry import transform
from louti_bringup.patrol_localization import (
    AlignmentTracker, ICPMatcher, Match, apply_transform, cloud_header,
    seed_alignment, transform_difference,
    validate_calibration,
)


def room(seed=9, count=750):
    rng = np.random.default_rng(seed)
    # Asymmetric room with surfaces in three directions; not a planar scan.
    x, y, z = rng.uniform(-3, 4, count), rng.uniform(-2, 3, count), rng.uniform(-.8, 2, count)
    points = np.vstack((np.column_stack((x, y, np.full(count, -.8))),
                        np.column_stack((np.full(count, -3.), y, z)),
                        np.column_stack((x, np.full(count, 3.), z)),
                        np.column_stack((np.full(count, 4.), y*.6, z*.75))))
    return points


class PatrolLocalizationTests(unittest.TestCase):
    def test_known_rigid_transform_preserves_three_dimensional_stair_height(self):
        saved = room()
        axis = np.array([.15, -.2, .8]); axis /= np.linalg.norm(axis)
        q = np.r_[axis*np.sin(.08), np.cos(.08)]
        actual = transform([1.1, -1.6, 2.8], q)
        source = apply_transform(saved, np.linalg.inv(actual))
        body = np.linalg.inv(actual) @ transform([0., 0., 0.], [0., 0., 0., 1.])
        guess = actual.copy(); guess[:3, 3] += [.12, -.08, .07]
        result = ICPMatcher(saved).align(source, guess, body, deadline_sec=3.)
        self.assertTrue(result.accepted, result.reason)
        distance, angle = transform_difference(result.matrix, actual, body[:3, 3])
        self.assertLess(distance, .025)
        self.assertLess(angle, .01)
        self.assertGreater(result.matrix[2, 3], 2.7)
        self.assertGreater(result.condition_ratio, 1e-5)

    def test_flat_floor_is_rejected_as_geometrically_underconstrained(self):
        x, y = np.meshgrid(np.linspace(-3, 3, 50), np.linspace(-3, 3, 50))
        points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.8)))
        result = ICPMatcher(points).align(points, np.eye(4), np.eye(4), deadline_sec=3.)
        self.assertFalse(result.accepted)
        self.assertIn('underconstrained', result.reason)

    def test_wrong_floor_and_unknown_pose_do_not_get_an_automatic_seed(self):
        floors = [{'id':'f1','z':0.,'body_z':.4}, {'id':'f2','z':3.,'body_z':3.4}]
        world = transform([.1, .2, -.15], [0.,0.,0.,1.])
        upstairs = transform([1., 2., 3.4], [0.,0.,0.,1.])
        seeded, floor = seed_alignment(upstairs, world, floors, .4)
        self.assertEqual(floor, 'f2')
        np.testing.assert_allclose(seeded @ world, upstairs)
        with self.assertRaises(ValueError):
            seed_alignment(transform([1.,2.,1.5], [0.,0.,0.,1.]), world, floors, .4)
        # Close duplicate floor definitions are ambiguous even if ICP could fit.
        with self.assertRaises(ValueError):
            seed_alignment(upstairs, world, floors+[{'id':'duplicate','z':3.1}], .4)
        tracker = AlignmentTracker()
        self.assertFalse(tracker.accept(Match(True, np.eye(4), 'accepted'), 1., [0,0,0]))

    def test_bad_overlap_and_excessive_tracking_correction_rejected(self):
        points = room()
        matcher = ICPMatcher(points)
        displaced = points+[20., 20., 20.]
        result = matcher.align(displaced, np.eye(4), np.eye(4), deadline_sec=3.)
        self.assertFalse(result.accepted)
        guess = np.eye(4); guess[2,3] = .25
        result = matcher.align(points, guess, np.eye(4), tracking=True, deadline_sec=3.)
        self.assertFalse(result.accepted)

    def test_three_confirmations_frozen_transform_and_session_invalidation(self):
        tracker = AlignmentTracker()
        tracker.set_session('session-a')
        tracker.set_seed(np.eye(4))
        matched = transform([.01, -.01, .02], [0.,0.,0.,1.])
        good = Match(True, matched, 'accepted')
        self.assertFalse(tracker.accept(good, 1., [0,0,0]))
        self.assertFalse(tracker.accept(good, 1.5, [0,0,0]))
        self.assertTrue(tracker.accept(good, 2., [0,0,0]))
        self.assertTrue(tracker.current(2.2, cloud_age=.1, odom_age=.05, live_valid=True))
        frozen, generation = tracker.matrix.copy(), tracker.generation
        tracker.locked = True
        slightly_changed = matched.copy(); slightly_changed[2,3] += .03
        self.assertTrue(tracker.accept(Match(True, slightly_changed, 'accepted'), 2.5, [0,0,0]))
        np.testing.assert_array_equal(tracker.matrix, frozen)
        self.assertEqual(tracker.generation, generation)
        with self.assertRaises(ValueError):
            tracker.set_seed(np.eye(4))
        upstairs_jump = matched.copy(); upstairs_jump[2,3] += 3.
        self.assertFalse(tracker.accept(Match(True, upstairs_jump, 'accepted'), 3., [0,0,0]))
        self.assertFalse(tracker.current(3., cloud_age=.1, odom_age=.05, live_valid=True))
        self.assertFalse(tracker.accept(good, 3.5, [0,0,0]))
        self.assertFalse(tracker.accept(good, 4., [0,0,0]))
        self.assertTrue(tracker.accept(good, 4.5, [0,0,0]))
        self.assertFalse(tracker.current(6.4, cloud_age=.1, odom_age=.05, live_valid=True))
        self.assertFalse(tracker.accept(good, 6.5, [0,0,0]))
        self.assertFalse(tracker.accept(good, 7., [0,0,0]))
        self.assertTrue(tracker.accept(good, 7.5, [0,0,0]))
        self.assertFalse(tracker.current(4.6, cloud_age=.8, odom_age=.05, live_valid=True))
        self.assertFalse(tracker.current(4.6, cloud_age=.1, odom_age=-.2, live_valid=True))
        tracker.set_session('session-b')
        self.assertIsNone(tracker.matrix)
        self.assertIsNone(tracker.seed)
        self.assertFalse(tracker.valid)

    def test_raw_header_reads_source_clock_without_decoding_array(self):
        for endian, prefix in (('<', b'\x00\x01\x00\x00'), ('>',b'\x00\x00\x00\x00')):
            name = b'louti_world\x00'
            raw = prefix+struct.pack(endian+'iII', 100, 125000000, len(name))+name+b'opaque cloud bytes'
            self.assertEqual(cloud_header(raw), 100.125)
        with self.assertRaises(ValueError):
            cloud_header(raw[:10])
        with self.assertRaises(ValueError):
            cloud_header(raw.replace(b'louti_world', b'wrong_world'))

    def test_saved_calibration_must_match_the_live_sensor_and_body_mount(self):
        il = transform([-.01, -.023, .044], [0.,0.,0.,1.])
        bl = transform([.3, .0, .2], [0.,0.,0.,1.])
        metadata = {'calibration': {'imu_from_lidar': il.tolist(),
                                   'lidar_from_body': np.linalg.inv(bl).tolist()}}
        validate_calibration(metadata, il, bl)
        wrong = bl.copy(); wrong[2,3] += .05
        with self.assertRaises(ValueError):
            validate_calibration(metadata, il, wrong)
        with self.assertRaises(ValueError):
            validate_calibration({}, il, bl)


if __name__ == '__main__':
    unittest.main()
