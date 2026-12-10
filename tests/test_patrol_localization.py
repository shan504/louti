"""Synthetic full-SE3 registration/epoch tests; no ROS or real actuation."""
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.geometry import transform
from louti_bringup.patrol_localization import (
    AlignmentTracker, ICPMatcher, Match, apply_transform, cloud_header,
    seed_alignment, transform_difference,
    validate_calibration,
    SeedReceipt, SavedStartSeeder, operator_feedback,
    spin_and_cleanup_localizer,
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
    def test_ros_shutdown_does_not_publish_to_invalid_context(self):
        ros, node = Mock(), Mock()
        ros.ok.return_value = False
        ros.spin.side_effect = RuntimeError('failed to initialize wait set: context is not valid')
        spin_and_cleanup_localizer(node, ros, False)
        node.valid_pub.publish.assert_not_called()
        node.worker.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        node.destroy_node.assert_called_once()
        ros.shutdown.assert_not_called()

    def test_live_ros_errors_are_not_hidden_and_cleanup_still_runs(self):
        ros, node = Mock(), Mock()
        ros.ok.return_value = True
        ros.spin.side_effect = RuntimeError('actual matcher failure')
        with self.assertRaisesRegex(RuntimeError, 'actual matcher failure'):
            spin_and_cleanup_localizer(node, ros, False)
        node.valid_pub.publish.assert_called_once_with(False)
        node.worker.shutdown.assert_called_once()
        node.destroy_node.assert_called_once()

    def test_shutdown_race_during_final_invalid_publication_is_quiet(self):
        ros, node = Mock(), Mock()
        ros.ok.side_effect = [True, False, False]
        node.valid_pub.publish.side_effect = RuntimeError('publisher context is invalid')
        spin_and_cleanup_localizer(node, ros, False)
        node.worker.shutdown.assert_called_once()
        node.destroy_node.assert_called_once()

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

    def test_multifloor_target_budget_does_not_create_false_residual_failure(self):
        # A correctly aligned upstairs scan in a multi-floor neighborhood.
        # Re-decimating that neighborhood to 45k points makes its nearest-point
        # distance exceed the 10 cm RMSE threshold despite correct geometry.
        rng = np.random.default_rng(44)
        planes = []
        for z in (0., 3.5, 7., 10.5):
            n = 140000
            planes.append(np.column_stack((rng.uniform(-14.,14.,n),
                rng.uniform(-11.,11.,n), np.full(n,z))))
        for axis, value in ((0,-5.), (0,6.), (1,-4.), (1,5.)):
            p = np.column_stack((rng.uniform(-14.,14.,70000),
                rng.uniform(-11.,11.,70000), rng.uniform(0.,10.5,70000)))
            p[:,axis] = value
            planes.append(p)
        cloud = np.vstack(planes)
        body = np.eye(4); body[:3,3] = [0.,0.,3.9]
        local = cloud[(cloud[:,2] > 3.4) & (cloud[:,2] < 6.5)
                      & (np.linalg.norm(cloud-body[:3,3], axis=1) < 12.)]
        scan = local[rng.choice(len(local),1400,False)]+rng.normal(0.,.008,(1400,3))
        matcher = ICPMatcher(cloud)
        result = matcher.align(scan, np.eye(4), body, tracking=True, deadline_sec=3.)
        self.assertGreater(result.target_count, 45000)
        self.assertLessEqual(result.map_index_count, 600000)
        self.assertLessEqual(result.source_count, 6000)
        self.assertTrue(result.accepted, result.reason)
        self.assertGreater(result.fitness, .95)
        self.assertLess(result.rmse, .06)
        self.assertLess(result.correction_m, .01)
        self.assertLess(result.correction_rad, .01)

    def test_shared_map_index_keeps_local_radius_and_rejects_remote_seed(self):
        near, remote = room(), room()+[40.,0.,0.]
        matcher = ICPMatcher(np.vstack((near, remote)))
        points, index = matcher._submap(np.zeros(3))
        self.assertIs(points, matcher.points)
        self.assertIs(index, matcher.tree)
        self.assertFalse(matcher.local_mask[matcher.points[:,0] > 30.].any())
        self.assertLess(matcher.local_count, len(matcher.points))
        with self.assertRaisesRegex(ValueError, 'Too few saved map points'):
            matcher._submap(np.array([80.,0.,0.]))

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

    def test_replay_accepts_quality_checked_correction_without_stricter_locked_gate(self):
        body = np.array([1., 12., 1.4])
        radians = np.deg2rad(8.)
        changed = transform([0., 0., 0.], [0., 0., np.sin(radians/2), np.cos(radians/2)])
        # Measure the correction at the robot, not at the distant world origin.
        changed[:3, 3] = body-changed[:3, :3] @ body + [.25, 0., 0.]
        for profile, expected in (('patrol', False), ('replay', True)):
            tracker = AlignmentTracker(runtime_profile=profile)
            tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
            for t in (1., 1.5, 2.):
                tracker.accept(Match(True, np.eye(4), 'accepted'), t, body)
            frozen, generation = tracker.matrix.copy(), tracker.generation
            tracker.locked = True
            for t in (2.5, 3., 3.5):
                self.assertEqual(tracker.accept(Match(True, changed, 'accepted'), t, body), expected)
                np.testing.assert_array_equal(tracker.matrix, frozen)
                self.assertEqual(tracker.generation, generation)
            self.assertAlmostEqual(tracker.alignment_audit['translation_m'], .25)
            self.assertAlmostEqual(tracker.alignment_audit['rotation_deg'], 8.)

    def test_replay_icp_tracking_budget_accepts_observable_quarter_meter_correction(self):
        points = room()
        guess = np.eye(4); guess[2, 3] = .25
        matcher = ICPMatcher(points, runtime_profile='replay')
        result = matcher.align(points, guess, np.eye(4), tracking=True, deadline_sec=3.)
        self.assertTrue(result.accepted, result.reason)
        self.assertAlmostEqual(result.correction_m, .25)
        self.assertLess(result.rmse, .01)
        self.assertGreater(result.condition_ratio, 1e-5)
        self.assertLess(result.position_std_m, .08)

    def test_replay_audit_stays_bounded_and_reports_measured_rejection(self):
        for shift, degrees in ((.31, 0.), (0., 10.1), (0., 180.)):
            tracker = AlignmentTracker(runtime_profile='replay')
            tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
            for t in (1., 1.5, 2.):
                tracker.accept(Match(True, np.eye(4), 'accepted'), t, [0.,0.,0.])
            tracker.locked = True
            radians = np.deg2rad(degrees)
            changed = transform([shift, 0., 0.], [0.,0.,np.sin(radians/2),np.cos(radians/2)])
            match = Match(True, changed, 'accepted')
            self.assertFalse(tracker.accept(match, 2.5, [0.,0.,0.]))
            self.assertEqual(tracker.accepted_at, 2.)
            self.assertFalse(tracker.current(2.5, cloud_age=.1, odom_age=.05, live_valid=True))
            status = operator_feedback(tracker, SeedReceipt(), 2.5, valid=False,
                body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
                registration_running=False, last_match=match)
            self.assertIn(f'实际修正 {shift:.3f} m / {degrees:.1f}°', status['reason'])
            self.assertIn('允许 0.300 m / 10.0°', status['reason'])
            tracker.set_session('live-b')
            self.assertIsNone(tracker.alignment_audit)

    def test_replay_correction_budget_does_not_accept_bad_quality_or_stale_pose(self):
        tracker = AlignmentTracker(runtime_profile='replay')
        tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
        for t in (1., 1.5, 2.):
            tracker.accept(Match(True, np.eye(4), 'accepted'), t, [0.,0.,0.])
        tracker.locked = True
        bad = Match(False, np.eye(4), 'Registration overlap or residual failed quality limits')
        self.assertFalse(tracker.accept(bad, 2.5, [0.,0.,0.]))
        self.assertFalse(tracker.current(2.5, cloud_age=.1, odom_age=.05, live_valid=True))
        for t, expected in ((3., False), (3.5, False), (4., True)):
            self.assertEqual(tracker.accept(Match(True, np.eye(4), 'accepted'), t, [0.,0.,0.]), expected)
        self.assertFalse(tracker.current(4.1, cloud_age=.1, odom_age=.8, live_valid=True, odom_timeout=.7))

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

    def test_actual_unequal_floor_body_heights_are_used_for_explicit_seed(self):
        floors = [{'id':'floor_1','z':-.593,'body_z':-.299},
                  {'id':'floor_2','z':2.933,'body_z':3.460}]
        body = transform([0.,0.,-.17], [0.,0.,0.,1.])
        for floor in floors:
            pose = transform([1.,2.,floor['body_z']], [0.,0.,0.,1.])
            alignment, selected = seed_alignment(pose, body, floors, .4)
            self.assertEqual(selected, floor['id'])
            np.testing.assert_allclose(alignment @ body, pose)

    def test_seed_rejection_and_missing_initial_pose_are_visible_in_status(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('new-live-session')
        inputs = dict(valid=False, body_present=True, live_valid=True,
                      cloud_age=.1, odom_age=.05, registration_running=False)
        status = operator_feedback(tracker, receipt, 1., **inputs)
        self.assertEqual(status['phase'], 'waiting_seed')
        self.assertFalse(status['seed_present'])
        self.assertEqual(status['seed_received_count'], 0)
        self.assertIn('initial_pose', status['waiting_for'])
        receipt.received(1.1)
        receipt.rejected('Wait for fresh live LIO before setting initial pose')
        status = operator_feedback(tracker, receipt, 1.2, **inputs)
        self.assertEqual(status['phase'], 'seed_rejected')
        self.assertEqual(status['seed_status'], 'rejected')
        self.assertEqual(status['seed_accepted_count'], 0)
        self.assertIn('再次设置', status['reason'])
        self.assertEqual(status['seed_received_count'], 1)
        receipt.received(1.3)
        tracker.set_seed(np.eye(4))
        receipt.accepted()
        inputs['registration_running'] = True
        status = operator_feedback(tracker, receipt, 1.4, **inputs)
        self.assertEqual(status['phase'], 'matching')
        self.assertTrue(status['seed_present'])
        self.assertEqual(status['seed_accepted_count'], 1)
        self.assertIsNone(status['seed_error'])

    def test_retried_match_failure_is_not_hidden_by_matching_status(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('new-live-session')
        receipt.received(1.)
        tracker.set_seed(np.eye(4))
        receipt.accepted()
        failed = Match(False, np.eye(4), 'Insufficient scan/map overlap')
        tracker.accept(failed, 2., [0.,0.,0.])
        status = operator_feedback(tracker, receipt, 2.1, valid=False,
            body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
            registration_running=True, last_match=failed)
        self.assertEqual(status['phase'], 'registration_rejected')
        self.assertIn('重叠不足', status['reason'])
        self.assertIn('正在重试', status['reason'])

    def test_stale_registration_never_reports_ready_with_fresh_live_inputs(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('new-live-session')
        tracker.set_seed(np.eye(4))
        tracker.matrix = np.eye(4)
        tracker.valid, tracker.reason, tracker.accepted_at = True, 'ready', 1.
        receipt.received(.5)
        receipt.accepted()
        for running in (False, True):
            status = operator_feedback(tracker, receipt, 3.5, valid=False,
                body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
                registration_running=running)
            self.assertEqual(status['phase'], 'registration_rejected')
            self.assertIn('过期', status['reason'])
            self.assertNotIn('定位已就绪', status['reason'])
            self.assertIn('map_registration', status['waiting_for'])

    def test_expired_audit_keeps_actual_match_rejection_visible(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
        tracker.matrix, tracker.accepted_at = np.eye(4), 1.
        failed = Match(False, np.eye(4), 'Insufficient scan/map overlap')
        tracker.accept(failed, 3., [1.,12.,1.4])
        status = operator_feedback(tracker, receipt, 3.5, valid=False,
            body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
            registration_running=True, last_match=failed)
        self.assertIn('重叠不足', status['reason'])
        self.assertTrue(status['registration_audit_stale'])
        self.assertFalse(status['last_match_accepted'])
        self.assertEqual(status['last_match_reason_detail'], failed.reason)

    def test_expired_audit_keeps_reconfirmation_progress_visible(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
        tracker.matrix, tracker.accepted_at = np.eye(4), 1.
        good = Match(True, np.eye(4), 'accepted')
        tracker.accept(good, 3., [1.,12.,1.4])
        status = operator_feedback(tracker, receipt, 3.1, valid=False,
            body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
            registration_running=False, last_match=good)
        self.assertEqual(status['phase'], 'confirming')
        self.assertIn('1/3', status['reason'])
        self.assertTrue(status['registration_audit_stale'])

    def test_upstairs_quality_failure_does_not_ask_to_return_to_start(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
        failed = Match(False, np.eye(4), 'Registration overlap or residual failed quality limits',
                       fitness=.51, rmse=.11, correspondences=400)
        inputs = dict(valid=False, body_present=True, live_valid=True,
            cloud_age=.1, odom_age=.05, registration_running=True, last_match=failed,
            initial_pose_mode='saved-start', initial_pose_source='saved_start')
        # The same diagnostic has different instructions before and after a
        # map alignment has actually been verified, regardless of live height.
        tracker.accept(failed, 1., [0.,0.,0.])
        self.assertIn('建图起点', operator_feedback(tracker, receipt, 1.1, **inputs)['reason'])
        tracker.matrix, tracker.accepted_at = np.eye(4), 1.
        tracker.accept(failed, 2., [1.,12.,3.4])
        status = operator_feedback(tracker, receipt, 2.1, **inputs)
        self.assertEqual(status['phase'], 'registration_rejected')
        self.assertIn('当前位置', status['reason'])
        self.assertNotIn('起点', status['reason'])
        self.assertIn('51.0% < 55%', status['reason'])
        self.assertIn('0.110 m > 0.100 m', status['reason'])
        self.assertNotIn('对应点 400 <', status['reason'])
        self.assertFalse(tracker.valid)

    def test_tracking_correction_failure_reports_measured_correction(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a'); tracker.set_seed(np.eye(4))
        tracker.matrix = np.eye(4)
        failed = Match(False, np.eye(4), 'Registration correction exceeds seeded pose limits',
                       correction_m=.24, correction_rad=np.deg2rad(4.))
        tracker.accept(failed, 2., [1.,12.,3.4])
        status = operator_feedback(tracker, receipt, 2.1, valid=False,
            body_present=True, live_valid=True, cloud_age=.1, odom_age=.05,
            registration_running=False, last_match=failed,
            initial_pose_mode='saved-start', initial_pose_source='saved_start')
        self.assertIn('0.240 m / 4.0°', status['reason'])
        self.assertIn('跟踪范围', status['reason'])
        self.assertNotIn('设置当前位置', status['reason'])
        self.assertFalse(tracker.valid)

    def saved_start_fixture(self, **kwargs):
        angle = .35
        metadata = {'start_body_pose': {'position':[4., -2., -.299],
                    'orientation':[0.,0.,np.sin(angle/2),np.cos(angle/2)]}}
        floors = [{'id':'floor_1','z':-.593,'body_z':-.299},
                  {'id':'floor_2','z':2.933,'body_z':3.460}]
        return SavedStartSeeder(metadata, floors, .4, **kwargs)

    def test_saved_start_is_opt_in_and_waits_for_fresh_calibrated_live_pose(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a')
        body = transform([.1, .2, -.15], [0.,0.,0.,1.])
        manual = self.saved_start_fixture(calibration_verified=True)
        self.assertIsNone(manual.maybe_seed(tracker, receipt, 1., world_body=body,
                                          live_valid=True, odom_age=.05))
        self.assertIsNone(tracker.seed)
        auto = self.saved_start_fixture(mode='saved-start', calibration_verified=True)
        for pose, live, age in ((None, True, .05), (body, False, .05),
                                (body, True, .8), (body, True, -.2)):
            self.assertIsNone(auto.maybe_seed(tracker, receipt, 1., world_body=pose,
                                              live_valid=live, odom_age=age))
        self.assertEqual(receipt.received_count, 0)
        self.assertEqual(auto.attempted_sessions, set())
        self.assertEqual(auto.maybe_seed(tracker, receipt, 2., world_body=body,
                                        live_valid=True, odom_age=.05), 'floor_1')
        start = auto.metadata['start_body_pose']
        np.testing.assert_allclose(tracker.seed @ body, transform(start['position'], start['orientation']), atol=1e-12)
        self.assertEqual(receipt.accepted_count, 1)
        self.assertFalse(tracker.valid)
        self.assertIsNone(tracker.matrix)

    def test_saved_start_attempt_is_once_per_session_and_does_not_hide_failed_matching(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a')
        auto = self.saved_start_fixture(mode='saved-start', calibration_verified=True)
        body = transform([.1, .2, -.15], [0.,0.,0.,1.])
        auto.maybe_seed(tracker, receipt, 1., world_body=body, live_valid=True, odom_age=.05)
        original, generation = tracker.seed.copy(), tracker.generation
        bad = Match(False, original, 'Insufficient scan/map overlap')
        tracker.accept(bad, 1.5, body[:3,3])
        for now in (2., 3., 4.):
            self.assertIsNone(auto.maybe_seed(tracker, receipt, now, world_body=body,
                                              live_valid=True, odom_age=.05))
        self.assertFalse(tracker.valid)
        self.assertEqual(tracker.reason, bad.reason)
        self.assertEqual(tracker.generation, generation)
        self.assertEqual(receipt.received_count, 1)
        tracker.set_session('live-b')
        self.assertEqual(auto.maybe_seed(tracker, receipt, 5., world_body=body,
                                        live_valid=True, odom_age=.05), 'floor_1')
        self.assertEqual(receipt.received_count, 2)
        self.assertFalse(tracker.valid)

    def test_saved_start_cannot_replace_missing_start_or_unverified_calibration_with_origin(self):
        body = transform([.1, .2, -.15], [0.,0.,0.,1.])
        for auto in (self.saved_start_fixture(mode='saved-start'),
                     SavedStartSeeder({}, [{'id':'floor_1','z':-.593,'body_z':-.299}], .4,
                                      mode='saved-start', calibration_verified=True)):
            tracker, receipt = AlignmentTracker(), SeedReceipt()
            tracker.set_session('live-a')
            self.assertIsNone(auto.maybe_seed(tracker, receipt, 1., world_body=body,
                                              live_valid=True, odom_age=.05))
            self.assertIsNone(tracker.seed)
            self.assertFalse(tracker.valid)
            self.assertEqual(receipt.status, 'rejected')

    def test_manual_override_and_mission_lock_prevent_automatic_reinitialization(self):
        body = transform([.1, .2, -.15], [0.,0.,0.,1.])
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a')
        auto = self.saved_start_fixture(mode='saved-start', calibration_verified=True)
        tracker.locked = True
        self.assertIsNone(auto.maybe_seed(tracker, receipt, 1., world_body=body,
                                          live_valid=True, odom_age=.05))
        tracker.locked = False
        auto.manual_override('live-a')
        self.assertIsNone(auto.maybe_seed(tracker, receipt, 2., world_body=body,
                                          live_valid=True, odom_age=.05))
        self.assertEqual(receipt.received_count, 0)
        self.assertIsNone(tracker.seed)

    def test_saved_start_wait_status_does_not_ask_for_clicking_initial_pose(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a')
        status = operator_feedback(tracker, receipt, 1., valid=False, body_present=False,
            live_valid=False, cloud_age=.1, odom_age=100., registration_running=False,
            initial_pose_mode='saved-start', initial_pose_source='saved_start')
        self.assertEqual(status['phase'], 'waiting_lio')
        self.assertEqual(status['initial_pose_mode'], 'saved-start')
        self.assertEqual(status['initial_pose_source'], 'saved_start')
        self.assertIn('自动使用保存起点', status['reason'])
        self.assertIn('无需点击', status['reason'])

    def test_saved_start_candidate_does_not_accept_incompatible_live_scene(self):
        tracker, receipt = AlignmentTracker(), SeedReceipt()
        tracker.set_session('live-a')
        auto = self.saved_start_fixture(mode='saved-start', calibration_verified=True)
        body = transform([.1, .2, -.15], [0.,0.,0.,1.])
        auto.maybe_seed(tracker, receipt, 1., world_body=body, live_valid=True, odom_age=.05)
        result = ICPMatcher(room()).align(room()+[7., 0., 0.], tracker.seed, body, deadline_sec=3.)
        self.assertFalse(result.accepted)
        self.assertFalse(tracker.accept(result, 2., body[:3,3]))
        self.assertIsNone(tracker.matrix)
        self.assertFalse(tracker.current(2., cloud_age=.1, odom_age=.05, live_valid=True))


if __name__ == '__main__':
    unittest.main()
