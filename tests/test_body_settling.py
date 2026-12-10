"""Exercise bounded startup, temporary timing gaps and semantic fault latches."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/louti_bringup'))
from louti_bringup.body_settling import BodySettling


class BodySettlingTests(unittest.TestCase):
    def sample(self, clock, dt, age=.1, synced=True):
        return clock.observe(1000. + dt - age, 1000. + dt, 100. + dt, synced)

    def ready(self):
        clock = BodySettling()
        for i in range(21):
            self.assertTrue(self.sample(clock, i * .05))
        self.assertTrue(clock.ready)
        return clock

    def test_initial_old_odometry_drains_without_relaxing_age_or_rebasing(self):
        clock = BodySettling()
        self.assertFalse(self.sample(clock, 0., age=.388))
        self.assertFalse(clock.fault)
        for i in range(21):
            self.assertTrue(self.sample(clock, .1 + i * .05, age=.176))
        self.assertTrue(clock.ready)
        self.assertAlmostEqual(clock.last_stamp, 1001.1 - .176)
        self.assertEqual(clock.dropped, 1)

    def test_both_one_second_and_twenty_consecutive_samples_required(self):
        clock = BodySettling()
        for i in range(20):
            self.assertTrue(self.sample(clock, i * .05))
            self.assertFalse(clock.ready)
        self.assertTrue(self.sample(clock, 1.0))
        self.assertTrue(clock.ready)
        sparse = BodySettling(min_samples=30)
        for i in range(21):
            self.sample(sparse, i * .05)
        self.assertFalse(sparse.ready)

    def test_startup_clock_wait_and_gap_reset_window_not_total_deadline(self):
        clock = BodySettling()
        for i in range(10):
            self.sample(clock, i * .05)
        self.assertFalse(self.sample(clock, .5, synced=False))
        self.assertEqual(clock.good, 0)
        self.assertIsNone(clock.last_stamp)
        started = clock.started
        self.assertTrue(self.sample(clock, .55))
        self.assertTrue(self.sample(clock, 1.0))
        self.assertEqual(clock.good, 1)
        self.assertEqual(clock.started, started)

    def test_persistent_delay_times_out_even_without_more_messages(self):
        clock = BodySettling()
        for i in range(15):
            self.assertFalse(self.sample(clock, float(i), age=.392))
        self.assertFalse(clock.healthy(1015., 115., True))
        self.assertIn('did not settle within 15s', clock.fault)
        self.assertFalse(self.sample(clock, 15.1))
        self.assertFalse(clock.ready)

    def test_deadline_starts_at_first_odometry_not_idle_node_launch(self):
        clock = BodySettling()
        self.assertFalse(clock.healthy(1000., 100., False))
        self.assertFalse(clock.healthy(1100., 200., False))
        self.assertFalse(clock.fault)
        self.assertTrue(self.sample(clock, 101.))
        self.assertEqual(clock.started, 201.)

    def test_runtime_bad_age_temporarily_pauses_and_requires_full_resettling(self):
        for age in (.388, -.11):
            with self.subTest(age=age):
                clock = self.ready()
                # Keep a strictly advancing source stamp even for the stale case.
                self.assertFalse(self.sample(clock, 1.5, age=age))
                self.assertFalse(clock.fault)
                self.assertFalse(clock.ready)
                self.assertTrue(clock.ever_ready)
                for i in range(20):
                    self.assertTrue(self.sample(clock, 1.6 + i * .05))
                    self.assertFalse(clock.ready)
                self.assertTrue(self.sample(clock, 2.65))
                self.assertTrue(clock.ready)

    def test_health_checks_current_source_age_not_only_receipt_age(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1001.21, 101.21, True))
        self.assertIn('source became stale', clock.reason)
        self.assertFalse(clock.fault)
        self.assertFalse(clock.ready)
        self.assertTrue(self.sample(clock, 1.22))
        self.assertEqual(clock.good, 1)

    def test_fresh_replacement_does_not_recheck_the_replaced_pose_age(self):
        clock = self.ready()
        # At receipt the old pose age is .31 s; the new pose is only .10 s
        # old, with both receipt and source intervals within the .30 s limit.
        self.assertTrue(self.sample(clock, 1.21))
        self.assertFalse(clock.fault)
        self.assertTrue(clock.ready)
        self.assertEqual(clock.good, 22)

    def test_valid_continuous_arrivals_near_budget_can_finish_settling(self):
        clock = BodySettling()
        for i in range(21):
            t = i*.05
            self.assertTrue(self.sample(clock, t, age=.29))
            if i >= 20:
                self.assertTrue(clock.healthy(1000+t, 100+t, True))
        self.assertTrue(clock.ready)
        self.assertEqual(clock.generation, 0)
        self.assertAlmostEqual(clock.last_stamp, 1000.71)
        # This change does not waive the CURRENT pose's absolute age limit.
        self.assertFalse(clock.healthy(1001.011, 101.011, True))
        self.assertIn('age=0.301s', clock.reason)

    def test_runtime_missing_clock_heartbeat_is_temporary(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1001.01, 101.01, False))
        self.assertIn('Sensor clock', clock.reason)
        self.assertFalse(clock.fault)
        self.assertTrue(self.sample(clock, 1.02))
        self.assertFalse(clock.ready)

    def test_after_first_ready_recovery_is_not_subject_to_first_start_deadline(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1020., 120., False))
        self.assertFalse(clock.fault)
        for i in range(22):
            self.assertTrue(self.sample(clock, 20.1 + i * .05))
        self.assertTrue(clock.ready)

    def test_rollback_watermark_survives_temporary_gap(self):
        clock = self.ready()
        clock.healthy(1001.21, 101.21, True)
        self.assertFalse(clock.observe(1000.9, 1001.22, 101.22, True))
        self.assertIn('timestamp reset', clock.fault)
        self.assertFalse(self.sample(clock, 2.))

    def test_true_ros_clock_jump_is_permanent(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1010., 101.01, True))
        self.assertIn('ROS clock jumped', clock.fault)
        self.assertFalse(self.sample(clock, 11.))

    def test_timestamp_reset_remains_fault_before_first_ready(self):
        clock = BodySettling()
        self.sample(clock, 0.)
        self.assertFalse(clock.observe(999.9, 1000.01, 100.01, True))
        self.assertIn('timestamp reset', clock.fault)

    def test_invalid_settings_rejected(self):
        for options in ({'max_age': 0}, {'settle_seconds': float('nan')},
                        {'startup_timeout': 1.}, {'min_samples': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BodySettling(**options)


if __name__ == '__main__':
    unittest.main()
