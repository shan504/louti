"""Clock tests run without ROS, network, or real robot interfaces."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/louti_bringup"))
from louti_bringup.sensor_clock import NS, Sample, SensorClock, aligned_message


class SensorClockTests(unittest.TestCase):
    ROS = 1_800_000_000 * NS
    SOURCE = ROS
    MONO = 100 * NS

    def packet(self, stream="lidar", *, dt=0, source_dt=None, ros_dt=None,
               timebase_delta=0, payload=None):
        source = self.SOURCE + (dt if source_dt is None else source_dt)
        return Sample(stream, source, self.ROS + (dt if ros_dt is None else ros_dt),
                      self.MONO + dt,
                      source + timebase_delta if stream == "lidar" else None, payload)

    def ready(self):
        clock = SensorClock()
        clock.accept(self.packet())
        clock.accept(self.packet("imu", dt=10_000_000))
        self.assertTrue(clock.healthy(self.ROS + 10_000_000, self.MONO + 10_000_000))
        return clock

    def test_zero_offset_preserves_delta_despite_receipt_jitter(self):
        clock = self.ready()
        offset = clock.offset_ns
        aligned = clock.accept(self.packet("imu", dt=35_000_000, source_dt=20_000_000))
        self.assertEqual(aligned[0].stamp_ns, self.ROS + 20_000_000)
        self.assertEqual(clock.offset_ns, offset)
        self.assertEqual(offset, 0)
        self.assertNotEqual(aligned[0].stamp_ns, aligned[0].sample.ros_ns)

    def test_delayed_first_lidar_does_not_shift_fresh_imu_into_future(self):
        clock = SensorClock()
        lidar = self.packet(source_dt=-180_000_000)
        lidar_out = clock.accept(lidar)
        imu = self.packet("imu", dt=5_000_000, source_dt=3_000_000)
        imu_out = clock.accept(imu)
        self.assertEqual(clock.offset_ns, 0)
        self.assertEqual(lidar_out[0].stamp_ns, lidar.source_ns)
        self.assertEqual(lidar_out[0].timebase_ns, lidar.timebase_ns)
        self.assertEqual(imu_out[0].stamp_ns, imu.source_ns)
        self.assertEqual(imu.ros_ns - imu_out[0].stamp_ns, 2_000_000)
        self.assertEqual(clock.fault, "")
        self.assertTrue(clock.healthy(imu.ros_ns, imu.mono_ns))

    def test_fresh_imu_before_buffered_first_lidar_keeps_original_times(self):
        clock = SensorClock()
        imu = self.packet("imu", source_dt=-2_000_000)
        self.assertEqual(clock.accept(imu), [])
        lidar = self.packet(dt=5_000_000, source_dt=-175_000_000)
        output = {row.sample.stream: row for row in clock.accept(lidar)}
        self.assertEqual(output["imu"].stamp_ns, imu.source_ns)
        self.assertEqual(output["lidar"].stamp_ns, lidar.source_ns)
        self.assertEqual(output["lidar"].timebase_ns, lidar.timebase_ns)
        self.assertEqual(clock.offset_ns, 0)
        self.assertTrue(clock.healthy(lidar.ros_ns, lidar.mono_ns))

    def test_first_lidar_drops_imu_prefix_aged_during_local_wait(self):
        clock = SensorClock()
        for i in range(102):
            dt = i * 5_000_000
            self.assertEqual(clock.accept(self.packet(
                "imu", dt=dt, source_dt=dt - 2_000_000)), [])
        lidar = self.packet(dt=505_000_000, source_dt=325_000_000)
        output = clock.accept(lidar)
        imu_output = [row for row in output if row.sample.stream == "imu"]
        self.assertEqual(len(imu_output), 100)
        self.assertEqual(imu_output[0].stamp_ns, self.ROS + 8_000_000)
        self.assertEqual(imu_output[-1].stamp_ns, self.ROS + 503_000_000)
        self.assertTrue(all(lidar.ros_ns - row.stamp_ns <= clock.max_age_ns
                            for row in output))
        self.assertEqual(clock.fault, "")
        self.assertTrue(clock.healthy(lidar.ros_ns, lidar.mono_ns))

    def test_first_lidar_rejects_when_newest_buffered_imu_is_stale(self):
        clock = SensorClock()
        clock.accept(self.packet("imu", source_dt=-2_000_000))
        self.assertEqual(clock.accept(self.packet(
            dt=505_000_000, source_dt=325_000_000)), [])
        self.assertIn("imu stamp is stale", clock.fault)
        self.assertFalse(clock.healthy(self.ROS + 505_000_000, self.MONO + 505_000_000))

    def test_preinit_imu_bad_age_is_rejected_at_receipt_and_latched(self):
        for source_dt, reason in ((-700_000_000, "stale"), (200_000_000, "future")):
            with self.subTest(reason=reason):
                clock = SensorClock()
                self.assertEqual(clock.accept(self.packet("imu", source_dt=source_dt)), [])
                self.assertIn(reason, clock.fault)
                self.assertEqual(clock.accept(self.packet(dt=250_000_000)), [])

    def test_first_lidar_keeps_imu_at_exact_age_limit(self):
        clock = SensorClock()
        clock.accept(self.packet("imu"))
        lidar = self.packet(dt=500_000_000, source_dt=320_000_000)
        output = clock.accept(lidar)
        self.assertEqual([row.sample.stream for row in output], ["imu", "lidar"])
        self.assertEqual(output[0].stamp_ns, self.ROS)
        self.assertTrue(clock.healthy(lidar.ros_ns, lidar.mono_ns))

    def test_native_uptime_epoch_is_rejected_instead_of_rebased(self):
        clock = SensorClock()
        native = Sample("lidar", 12 * NS, self.ROS, self.MONO, 12 * NS)
        self.assertEqual(clock.accept(native), [])
        self.assertIn("epoch rebasing is unsupported", clock.fault)
        self.assertEqual(clock.offset_ns, 0)
        self.assertEqual(clock.accept(self.packet(dt=NS)), [])

    def test_already_stale_first_scan_is_not_made_fresh(self):
        clock = SensorClock()
        self.assertEqual(clock.accept(self.packet(source_dt=-700_000_000)), [])
        self.assertIn("stale", clock.fault)
        self.assertEqual(clock.offset_ns, 0)

    def test_imu_before_lidar_is_buffered_and_retains_time_offset(self):
        clock = SensorClock()
        self.assertEqual(clock.accept(self.packet("imu")), [])
        self.assertFalse(clock.healthy(self.ROS, self.MONO))
        aligned = clock.accept(self.packet(dt=20_000_000))
        self.assertEqual([row.sample.stream for row in aligned], ["imu", "lidar"])
        self.assertEqual(aligned[1].stamp_ns - aligned[0].stamp_ns, 20_000_000)
        self.assertTrue(clock.healthy(self.ROS + 20_000_000, self.MONO + 20_000_000))

    def test_only_one_stream_never_reports_valid(self):
        clock = SensorClock()
        clock.accept(self.packet())
        self.assertFalse(clock.healthy(self.ROS + NS, self.MONO + NS))

    def test_points_timebase_and_imu_values_are_preserved(self):
        point = SimpleNamespace(offset_time=12345678, x=0.2)
        lidar = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=self.SOURCE // NS, nanosec=0),
                                                      frame_id="louti/lidar"),
                                timebase=self.SOURCE, points=[point])
        clock = SensorClock()
        aligned = clock.accept(self.packet(payload=lidar))[0]
        out = aligned_message(aligned)
        self.assertEqual(out.timebase, self.ROS)
        self.assertEqual(out.points[0].offset_time, point.offset_time)
        self.assertIs(out.points, lidar.points)
        self.assertIs(out.points[0], point)
        self.assertIsNot(out.header, lidar.header)
        self.assertIsNot(out.header.stamp, lidar.header.stamp)
        self.assertEqual(out.header.frame_id, "louti/lidar")
        self.assertEqual(lidar.timebase, self.SOURCE)
        self.assertEqual((lidar.header.stamp.sec, lidar.header.stamp.nanosec), (self.SOURCE // NS, 0))
        self.assertEqual((out.header.stamp.sec, out.header.stamp.nanosec), (self.SOURCE // NS, 0))
        imu = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=self.SOURCE // NS, nanosec=5)),
                              linear_acceleration=SimpleNamespace(x=0.0, y=0.0, z=1.0))
        out = aligned_message(clock.accept(self.packet("imu", dt=5, payload=imu))[0])
        self.assertEqual(out.linear_acceleration.z, 1.0)
        self.assertIs(out.linear_acceleration, imu.linear_acceleration)
        self.assertEqual(imu.header.stamp.sec, self.SOURCE // NS)
        self.assertEqual((out.header.stamp.sec, out.header.stamp.nanosec), (self.SOURCE // NS, 5))

    def test_timebase_mismatch_fault_is_latched(self):
        clock = SensorClock()
        self.assertEqual(clock.accept(self.packet(timebase_delta=1_000_000)), [])
        self.assertIn("timebase", clock.fault)
        self.assertEqual(clock.accept(self.packet(dt=NS)), [])

    def test_zero_stamp_rejected(self):
        clock = SensorClock()
        self.assertEqual(clock.accept(Sample("lidar", 0, self.ROS, self.MONO, 0)), [])
        self.assertIn("zero", clock.fault)

    def test_duplicate_and_backward_stamps_are_rejected(self):
        for source_dt in (0, -1):
            with self.subTest(source_dt=source_dt):
                clock = SensorClock()
                clock.accept(self.packet())
                self.assertEqual(clock.accept(self.packet(dt=10, source_dt=source_dt)), [])
                self.assertIn("reset", clock.fault)

    def test_future_source_clock_jump_is_rejected(self):
        clock = self.ready()
        self.assertEqual(clock.accept(self.packet("imu", dt=20_000_000, source_dt=NS)), [])
        self.assertIn("future", clock.fault)

    def test_stale_source_stamp_rejected_without_sliding_offset(self):
        clock = SensorClock(stream_timeout_sec=2.0)
        clock.accept(self.packet())
        clock.accept(self.packet("imu", dt=1))
        offset = clock.offset_ns
        self.assertEqual(clock.accept(self.packet("lidar", dt=700_000_000,
                                                 source_dt=10_000_000)), [])
        self.assertIn("stale", clock.fault)
        self.assertEqual(clock.offset_ns, offset)

    def test_ros_clock_jump_does_not_change_sensor_offset(self):
        clock = self.ready()
        self.assertEqual(clock.accept(self.packet("imu", dt=20_000_000, ros_dt=NS)), [])
        self.assertIn("ROS clock jumped", clock.fault)

    def test_stalled_stream_heartbeat_latches_fault(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(self.ROS + 600_000_000, self.MONO + 600_000_000))
        self.assertIn("stale", clock.fault)
        self.assertEqual(clock.accept(self.packet(dt=650_000_000)), [])

    def test_callback_detects_timeout_even_if_timer_did_not_run(self):
        clock = self.ready()
        self.assertEqual(clock.accept(self.packet(dt=650_000_000)), [])
        self.assertIn("timed out", clock.fault)

    def test_preinit_queue_is_bounded_and_recent(self):
        clock = SensorClock(preinit_queue_size=3)
        for n in range(10):
            clock.accept(self.packet("imu", dt=n * 10_000_000))
        released = clock.accept(self.packet(dt=100_000_000))
        self.assertEqual(len(released), 4)
        self.assertEqual(released[0].sample.source_ns, self.SOURCE + 70_000_000)

    def test_cross_sensor_epoch_mismatch_rejects_whole_first_batch(self):
        clock = SensorClock()
        clock.accept(self.packet("imu", source_dt=10 * NS))
        self.assertEqual(clock.accept(self.packet(dt=10_000_000)), [])
        self.assertIn("future", clock.fault)

    def test_invalid_parameters_rejected(self):
        for kwargs in ({"max_age_sec": 0}, {"clock_jump_sec": float("nan")},
                       {"preinit_queue_size": 0}, {"timebase_tolerance_ns": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SensorClock(**kwargs)


if __name__ == "__main__":
    unittest.main()
