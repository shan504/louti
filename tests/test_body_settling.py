"""Exercise bounded startup and irreversible live odometry timing failures."""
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

    def test_runtime_stale_or_future_fault_never_returns_to_startup(self):
        for age in (.388, -.11):
            with self.subTest(age=age):
                clock = self.ready()
                # Keep a strictly advancing source stamp even for the stale case.
                self.assertFalse(self.sample(clock, 1.5, age=age))
                self.assertTrue(clock.fault)
                self.assertTrue(clock.ready)
                self.assertFalse(self.sample(clock, 1.55))

    def test_health_checks_current_source_age_not_only_receipt_age(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1001.21, 101.21, True))
        self.assertIn('source became stale', clock.fault)
        self.assertFalse(self.sample(clock, 1.22))

    def test_callback_detects_source_expiry_missed_by_health_timer(self):
        clock = self.ready()
        # The previous stamp is 1000.9; this arrives .21 s later with a fresh
        # new stamp, but the old source already expired between callbacks.
        self.assertFalse(self.sample(clock, 1.21))
        self.assertIn('source timed out', clock.fault)

    def test_runtime_clock_failure_is_latched(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(1001.01, 101.01, False))
        self.assertIn('Sensor clock', clock.fault)
        self.assertFalse(self.sample(clock, 1.02))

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
