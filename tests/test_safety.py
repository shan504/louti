"""Safety state regressions run without ROS or robot hardware."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/louti_bringup"))
from louti_bringup.safety import (Limits, SafetyGate, fresh_header,
    gate_heartbeat_problem, GATE_STATUS_PERIOD, GATE_HEARTBEAT_TIMEOUT)


def ready(gate, now=10.0, command=(0.20, 0.0, 0.0)):
    for sensor in gate.SENSOR_NAMES:
        gate.update_sensor(sensor, now, True)
    gate.update_command(now, *command)


class SafetyTests(unittest.TestCase):
    def test_one_missed_status_and_scheduler_jitter_do_not_revoke_observed_arm(self):
        # Original 5 Hz observation: skip 10.2, receive the next at 10.4.
        # Previously the mission faulted at 10.301 although commands continued.
        for now in (10.1, 10.21, 10.301, 10.399, 10.45):
            self.assertEqual(gate_heartbeat_problem(True, 10., now), '')
        self.assertIn('心跳过期', gate_heartbeat_problem(True, 10., 10.51))
        self.assertIn('心跳过期', gate_heartbeat_problem(True, -math.inf, 10.))
        self.assertIn('心跳过期', gate_heartbeat_problem(True, 10.1, 10.))
        self.assertGreaterEqual(GATE_HEARTBEAT_TIMEOUT/GATE_STATUS_PERIOD, 5.)
        self.assertEqual(Limits().command_timeout, .25)

    def test_explicit_disarm_is_immediate_and_first_cause_is_reported(self):
        status = dict(armed=False, reason='operator disarmed', blocking='invalid route',
                      last_stop={'reason':'stale command'})
        reason = gate_heartbeat_problem(False, 10.01, 10.02, status, 10.01)
        self.assertIn('stale command', reason)
        self.assertNotIn('invalid route', reason)
        self.assertNotIn('stale command', gate_heartbeat_problem(False, 11., 11., status, 10.))

    def test_first_stop_survives_cleanup_and_rearm_starts_a_new_event(self):
        gate = SafetyGate(); ready(gate); gate.arm(10.)
        gate.update_command(10.01, .2, 0., -.02)
        for name in gate.SENSOR_NAMES:
            gate.update_sensor(name, 10.3)
        self.assertEqual(gate.step(10.3).kind, 'stop')
        first = gate.last_stop
        self.assertEqual(first['reason'], 'stale command')
        self.assertEqual(first['command'][2], (.2, 0., -.02))
        gate.update_sensor('route', 10.31, False)
        gate.disarm('operator disarmed')
        self.assertIs(gate.last_stop, first)
        self.assertEqual(gate.stop_sequence, 1)
        self.assertTrue(first['samples']['route'][1])
        gate.step(10.32); gate.step(10.33)
        ready(gate, 10.34)
        self.assertTrue(gate.arm(10.34)[0])
        self.assertIsNone(gate.last_stop)
        gate.update_sensor('route', 10.35, False)
        self.assertEqual(gate.last_stop['reason'], 'invalid route')
        self.assertEqual(gate.stop_sequence, 2)

    def test_dry_disarm_does_not_invent_a_motion_stop_event(self):
        gate = SafetyGate(); gate.disarm('operator disarmed')
        self.assertIsNone(gate.last_stop)
        self.assertEqual(gate.stop_sequence, 0)

    def test_dry_start_and_shutdown_never_emit_stop(self):
        gate = SafetyGate()
        self.assertIsNone(gate.step(10.0))
        ready(gate)
        self.assertIsNone(gate.step(10.01))
        gate.disarm()
        self.assertIsNone(gate.step(10.02))

    def test_all_inputs_and_current_command_required_before_arm(self):
        gate = SafetyGate()
        for sensor in gate.SENSOR_NAMES:
            self.assertFalse(gate.arm(10.0)[0])
            gate.update_sensor(sensor, 10.0)
        self.assertFalse(gate.arm(10.0)[0])
        gate.update_command(10.0, 0, 0, 0)
        self.assertTrue(gate.arm(10.0)[0])

    def test_command_before_arm_cannot_replay(self):
        gate = SafetyGate()
        ready(gate)
        self.assertTrue(gate.arm(10.0)[0])
        self.assertEqual(gate.step(10.01).kind, "stop")
        gate.update_command(10.02, 0.2, 0, 0)
        output = gate.step(10.03)
        self.assertEqual(output.kind, "move")
        self.assertGreater(output.vx, 0)
        self.assertLessEqual(output.vx, 0.3 * 0.02 + 1e-12)

    def test_no_new_command_latches_disarm(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        for sensor in gate.SENSOR_NAMES:
            gate.update_sensor(sensor, 10.26)
        self.assertEqual(gate.step(10.26).kind, "stop")
        self.assertFalse(gate.armed)
        self.assertIn("no new command", gate.reason)

    def test_each_stale_sensor_stops_and_requires_rearm(self):
        for sensor in SafetyGate.SENSOR_NAMES:
            with self.subTest(sensor=sensor):
                gate = SafetyGate()
                ready(gate)
                gate.arm(10.0)
                for name in gate.SENSOR_NAMES:
                    if name != sensor:
                        gate.update_sensor(name, 10.6)
                gate.update_command(10.6, 0.2, 0, 0)
                self.assertEqual(gate.step(10.6).kind, "stop")
                self.assertFalse(gate.armed)
                ready(gate, 10.61)
                self.assertEqual(gate.step(10.61).kind, "stop")
                self.assertEqual(gate.step(10.62).kind, "stop")
                self.assertIsNone(gate.step(10.63))
                self.assertFalse(gate.armed)
                self.assertTrue(gate.arm(10.64)[0])

    def test_invalid_route_latches_immediately_between_ticks(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        gate.update_sensor("route", 10.01, False)
        self.assertFalse(gate.armed)
        gate.update_sensor("route", 10.02, True)
        self.assertFalse(gate.armed)
        self.assertEqual(gate.step(10.02).kind, "stop")

    def test_stale_command_does_not_replay(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        gate.update_command(10.01, 0.2, 0, 0)
        for name in gate.SENSOR_NAMES:
            gate.update_sensor(name, 10.3)
        self.assertEqual(gate.step(10.3).kind, "stop")
        self.assertEqual(gate.reason, "stale command")

    def test_nonfinite_command_rejected_even_when_disabled(self):
        for bad in (math.nan, math.inf, -math.inf):
            gate = SafetyGate()
            ready(gate)
            gate.update_command(10.0, bad, 0, 0)
            self.assertFalse(gate.arm(10.0)[0])
            self.assertIsNone(gate.step(10.1))

    def test_invalid_command_while_armed_stops(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        gate.update_command(10.01, 0, 0, 0, valid=False)
        self.assertFalse(gate.armed)
        self.assertEqual(gate.step(10.02).kind, "stop")

    def test_competing_publisher_blocks_and_latches(self):
        gate = SafetyGate()
        ready(gate)
        self.assertFalse(gate.arm(10.0, "farm is active")[0])
        self.assertIsNone(gate.step(10.01))
        self.assertTrue(gate.arm(10.02)[0])
        self.assertEqual(gate.step(10.03, "farm is active").kind, "stop")
        self.assertFalse(gate.armed)

    def test_stops_are_bounded_and_repeated_disarm_does_not_extend(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        gate.disarm()
        for i in range(3):
            gate.disarm()
            self.assertEqual(gate.step(10.01 + i * .01).kind, "stop")
        self.assertIsNone(gate.step(10.1))

    def test_rearm_rejected_during_pending_stop(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        gate.disarm()
        ready(gate, 10.01)
        self.assertFalse(gate.arm(10.01)[0])

    def test_speed_caps_and_acceleration(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        previous = (0, 0, 0)
        for i in range(1, 101):
            now = 10.0 + .02 * i
            ready(gate, now, (10, -10, 10))
            out = gate.step(now)
            self.assertLessEqual(abs(out.vx), .20)
            self.assertLessEqual(abs(out.vy), .08)
            self.assertLessEqual(abs(out.yaw), .35)
            for old, new, accel in zip(previous, (out.vx, out.vy, out.yaw), (.3, .3, .6)):
                self.assertLessEqual(abs(new - old), accel * .02 + 1e-12)
            previous = (out.vx, out.vy, out.yaw)

    def test_planner_stop_is_immediate_not_ramped(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        ready(gate, 10.02)
        self.assertGreater(gate.step(10.02).vx, 0)
        gate.update_command(10.03, 0, 0, 0)
        self.assertEqual(gate.step(10.04).kind, "stop")
        self.assertEqual(gate.last_output, (0, 0, 0))
        self.assertTrue(gate.armed)

    def test_stop_translation_for_turn_is_immediate(self):
        gate = SafetyGate()
        ready(gate)
        gate.arm(10.0)
        ready(gate, 10.02)
        gate.step(10.02)
        gate.update_command(10.03, 0, 0, .2)
        self.assertEqual(gate.step(10.04).vx, 0)

    def test_header_clock_contract(self):
        self.assertTrue(fresh_header(100.0, 100.1, .3, .1))
        for stamp in (0, 99, 101, math.nan):
            self.assertFalse(fresh_header(stamp, 100.0, .3, .1))

    def test_invalid_limits_cannot_start(self):
        for val in (0, -1, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                Limits(max_vx=val)


if __name__ == "__main__":
    unittest.main()
