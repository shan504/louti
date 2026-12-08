"""Clock tests run without ROS, network, or real robot interfaces."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/louti_bringup"))
from louti_bringup.sensor_clock import NS, Sample, SensorClock, aligned_message


class SensorClockTests(unittest.TestCase):
    SOURCE = 12 * NS
    ROS = 1_800_000_000 * NS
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

    def test_fixed_common_offset_preserves_delta_despite_receipt_jitter(self):
        clock = self.ready()
        offset = clock.offset_ns
        aligned = clock.accept(self.packet("imu", dt=35_000_000, source_dt=20_000_000))
        self.assertEqual(aligned[0].stamp_ns, self.ROS + 20_000_000)
        self.assertEqual(clock.offset_ns, offset)
        self.assertNotEqual(aligned[0].stamp_ns, aligned[0].sample.ros_ns)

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
        lidar = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=0),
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
        self.assertEqual((lidar.header.stamp.sec, lidar.header.stamp.nanosec), (12, 0))
        imu = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=5)),
                              linear_acceleration=SimpleNamespace(x=0.0, y=0.0, z=1.0))
        out = aligned_message(clock.accept(self.packet("imu", dt=5, payload=imu))[0])
        self.assertEqual(out.linear_acceleration.z, 1.0)
        self.assertIs(out.linear_acceleration, imu.linear_acceleration)
        self.assertEqual(imu.header.stamp.sec, 12)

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
