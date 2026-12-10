"""Clock tests run without ROS, network, or real robot interfaces."""
from pathlib import Path
from types import SimpleNamespace
import sys
import struct
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/louti_bringup"))
from louti_bringup.sensor_clock import (NS, Sample, SensorClock, StartupSensorClock,
                                       AlignedSample, aligned_message, serialized_sensor_stamp)
from louti_bringup.sensor_timing import sensor_timing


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
        self.assertIn("lidar: receipt_gap=0.600s > 0.500s", clock.fault)
        self.assertIn("imu: receipt_gap=0.590s > 0.500s", clock.fault)
        self.assertEqual(clock.accept(self.packet(dt=650_000_000)), [])

    def test_continuous_delayed_scans_do_not_expire_between_packets(self):
        # 10 Hz LiDAR with 450 ms first-point age, 200 Hz IMU, and heartbeats
        # just before the next packet. Every packet meets the original budget.
        # The old heartbeat re-aged the previous LiDAR and latched at 504 ms.
        clock = SensorClock()
        for i in range(401):
            dt = i * 5_000_000
            if i % 20 == 0:
                sample = self.packet('lidar', dt=dt, source_dt=dt-450_000_000)
                rows = clock.accept(sample)
                self.assertEqual(rows[-1].stamp_ns, sample.source_ns)
                self.assertEqual(rows[-1].timebase_ns, sample.timebase_ns)
            sample = self.packet('imu', dt=dt, source_dt=dt-2_000_000)
            rows = clock.accept(sample)
            self.assertEqual(rows[-1].stamp_ns, sample.source_ns)
            self.assertTrue(clock.healthy(self.ROS+dt+4_000_000, self.MONO+dt+4_000_000),
                            clock.fault)
        self.assertEqual(clock.fault, '')
        self.assertEqual(clock.offset_ns, 0)

    def test_continuous_arrivals_cannot_hide_an_incoming_old_packet(self):
        clock = SensorClock()
        clock.accept(self.packet('lidar', source_dt=-450_000_000))
        clock.accept(self.packet('imu', dt=1_000_000))
        self.assertTrue(clock.healthy(self.ROS+90_000_000, self.MONO+90_000_000))
        self.assertEqual(clock.accept(self.packet('lidar', dt=100_000_000,
                                                 source_dt=-401_000_000)), [])
        self.assertIn('arrival_age=0.501s, limit=0.500s', clock.fault)
        self.assertEqual(clock.accept(self.packet('imu', dt=101_000_000)), [])

    def test_actual_lidar_silence_is_detected_while_imu_continues(self):
        clock = self.ready()
        for i in range(3, 101):
            dt = i * 5_000_000
            self.assertTrue(clock.accept(self.packet('imu', dt=dt)))
        self.assertEqual(clock.accept(self.packet('imu', dt=505_000_000)), [])
        self.assertIn('lidar: receipt_gap=0.505s', clock.fault)
        self.assertNotIn('imu: receipt_gap=', clock.fault)

    def test_replay_receipt_budget_accepts_501ms_and_latches_after_800ms(self):
        for missing, active in [('lidar', 'imu'), ('imu', 'lidar')]:
            with self.subTest(missing=missing):
                clock = SensorClock(stream_timeout_sec=sensor_timing('replay').raw_stream_timeout)
                clock.accept(self.packet('lidar'))
                clock.accept(self.packet('imu'))
                self.assertTrue(clock.healthy(self.ROS, self.MONO))
                for dt in (500_000_000, 501_000_000, 700_000_000, 800_000_000):
                    self.assertTrue(clock.accept(self.packet(active, dt=dt)), clock.fault)
                    self.assertTrue(clock.healthy(self.ROS+dt, self.MONO+dt), clock.fault)
                self.assertFalse(clock.healthy(self.ROS+801_000_000, self.MONO+801_000_000))
                self.assertIn(missing+': receipt_gap=0.801s > 0.800s', clock.fault)
                self.assertEqual(clock.accept(self.packet(missing, dt=802_000_000)), [])

    def test_replay_gap_recovery_preserves_stamp_and_rejects_stale_arrival(self):
        for age in (120_000_000, 501_000_000):
            clock = SensorClock(stream_timeout_sec=sensor_timing('replay').raw_stream_timeout)
            clock.accept(self.packet('lidar'))
            clock.accept(self.packet('imu'))
            self.assertTrue(clock.healthy(self.ROS, self.MONO))
            clock.accept(self.packet('imu', dt=500_000_000))
            sample = self.packet('lidar', dt=600_000_000, source_dt=600_000_000-age)
            result = clock.accept(sample)
            if age == 120_000_000:
                self.assertEqual(result[-1].stamp_ns, sample.source_ns)
                self.assertTrue(clock.healthy(self.ROS+600_000_000, self.MONO+600_000_000))
            else:
                self.assertEqual(result, [])
                self.assertIn('arrival_age=0.501s, limit=0.500s', clock.fault)
            self.assertEqual(clock.offset_ns, 0)

    def test_actual_imu_silence_is_detected_while_lidar_continues(self):
        clock = self.ready()
        for i in range(1, 6):
            self.assertTrue(clock.accept(self.packet('lidar', dt=i*100_000_000)))
        self.assertFalse(clock.healthy(self.ROS+511_000_000, self.MONO+511_000_000))
        self.assertIn('imu: receipt_gap=0.501s', clock.fault)
        self.assertNotIn('lidar: receipt_gap=', clock.fault)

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


class SerializedSensorClockTests(unittest.TestCase):
    STAMP = 1_800_000_000 * NS + 123456789

    def cdr(self, stream="lidar", frame="louti_lidar", endian="<", count=2):
        frame_bytes = frame.encode("utf-8") + b"\0"
        data = bytearray(b"\0\1\0\0" if endian == "<" else b"\0\0\0\0")
        data.extend(struct.pack(endian + "iII", 1_800_000_000, 123456789, len(frame_bytes)))
        data.extend(frame_bytes)
        data.extend(b"\0" * (-(len(data) - 4) % 8))
        if stream == "imu":
            data.extend(struct.pack(endian + "37d", *[i / 8.0 for i in range(37)]))
        else:
            data.extend(struct.pack(endian + "QI4BI", self.STAMP, count, 1, 0, 0, 0, count))
            for i in range(count):
                data.extend(b"\0" * (-(len(data) - 4) % 4))
                data.extend(struct.pack(endian + "IfffBBB", 1000 + i, .125, -1.25, 2.5, 7, 16, i % 4))
        return bytes(data)

    def test_cdr1_endianness_and_frame_alignment(self):
        for endian in ("<", ">"):
            for frame in ["x" * length for length in range(32)] + ["雷达_imu"]:
                for stream in ("lidar", "imu"):
                    with self.subTest(endian=endian, frame=frame, stream=stream):
                        self.assertEqual(serialized_sensor_stamp(self.cdr(stream, frame, endian), stream),
                                         (self.STAMP, self.STAMP if stream == "lidar" else None))

    def test_raw_zero_offset_returns_identical_bytes(self):
        for stream in ("lidar", "imu"):
            raw = self.cdr(stream)
            stamp, base = serialized_sensor_stamp(raw, stream)
            sample = Sample(stream, stamp, stamp, 100 * NS, base, raw)
            output = aligned_message(AlignedSample(sample, stamp, base))
            self.assertIs(output, raw)
            self.assertEqual(output, raw)
            with self.assertRaisesRegex(ValueError, "zero timestamp offset"):
                aligned_message(AlignedSample(sample, stamp + 1, base))
        with self.assertRaisesRegex(ValueError, "zero timestamp offset"):
            aligned_message(AlignedSample(sample, stamp, 12))

    def test_known_cdr_options_and_tail_padding_are_preserved(self):
        raw = bytearray(self.cdr())
        raw[3] = 1
        raw = bytes(raw) + b"\0\0\0"
        self.assertEqual(serialized_sensor_stamp(raw, "lidar"), (self.STAMP, self.STAMP))
        sample = Sample("lidar", self.STAMP, self.STAMP, NS, self.STAMP, raw)
        self.assertIs(aligned_message(AlignedSample(sample, self.STAMP, self.STAMP)), raw)

    def test_unknown_encapsulation_truncation_and_bad_stamp_rejected(self):
        good = self.cdr()
        bad = [good[:n] for n in (0, 3, 8, 15, 18, len(good) - 1)]
        bad += [b"\0\x03" + good[2:], b"\0\x07" + good[2:]]
        for field_offset, fmt, value in ((4, "i", -1), (8, "I", NS)):
            changed = bytearray(good)
            struct.pack_into("<" + fmt, changed, field_offset, value)
            bad.append(bytes(changed))
        for payload in bad:
            with self.subTest(length=len(payload)), self.assertRaises(ValueError):
                serialized_sensor_stamp(payload, "lidar")
        with self.assertRaises(ValueError):
            serialized_sensor_stamp(self.cdr("imu")[:-1], "imu")

    def test_malformed_frame_and_point_metadata_rejected(self):
        good = self.cdr(frame="abc")
        bad = []
        for length in (0, 1025, len(good) + 1):
            changed = bytearray(good)
            struct.pack_into("<I", changed, 12, length)
            bad.append(bytes(changed))
        for offset, value in ((19, 1), (17, 0), (16, 255)):
            changed = bytearray(good)
            changed[offset] = value
            bad.append(bytes(changed))
        changed = bytearray(good)
        struct.pack_into("<I", changed, 28, 999)  # point_num; timebase starts at 20
        bad.append(bytes(changed))
        for payload in bad:
            with self.subTest(payload=payload[:20]), self.assertRaises(ValueError):
                serialized_sensor_stamp(payload, "lidar")

    def test_serialization_fault_is_latched_during_startup(self):
        clock = StartupSensorClock()
        clock.reject_payload("Invalid serialized lidar: truncated")
        self.assertIn("truncated", clock.fault)
        self.assertFalse(clock.healthy(self.STAMP, NS))
        self.assertEqual(clock.accept(Sample("lidar", self.STAMP, self.STAMP, NS, self.STAMP)), [])


class StartupSensorClockTests(unittest.TestCase):
    ROS, SOURCE, MONO = SensorClockTests.ROS, SensorClockTests.SOURCE, SensorClockTests.MONO
    packet = SensorClockTests.packet

    def feed(self, clock, *, start=0, count=11, imu_age=2_000_000, lidar_age=180_000_000):
        output = []
        for i in range(count):
            dt = start + i * 100_000_000
            output.extend(clock.accept(self.packet("imu", dt=dt, source_dt=dt - imu_age)))
            output.extend(clock.accept(self.packet("lidar", dt=dt, source_dt=dt - lidar_age)))
        return output

    def ready(self):
        clock = StartupSensorClock()
        self.assertTrue(self.feed(clock))
        self.assertTrue(clock.active)
        self.assertTrue(clock.healthy(self.ROS + NS, self.MONO + NS))
        return clock

    def test_stale_startup_imu_is_drained_before_fresh_streams_lock(self):
        clock = StartupSensorClock()
        self.assertEqual(clock.accept(self.packet("imu", source_dt=-3 * NS)), [])
        self.assertEqual(clock.fault, "")
        self.assertFalse(clock.healthy(self.ROS, self.MONO))
        output = self.feed(clock, start=10_000_000)
        self.assertTrue(output)
        self.assertEqual(clock.offset_ns, 0)
        self.assertEqual(clock.dropped["imu_stale"], 1)
        self.assertTrue(all(row.stamp_ns == row.sample.source_ns for row in output))
        clouds = [row for row in output if row.sample.stream == "lidar"]
        self.assertEqual(len(clouds), 1)
        self.assertEqual(clouds[0].timebase_ns, clouds[0].sample.timebase_ns)
        self.assertEqual(clouds[0].stamp_ns, self.ROS + 830_000_000)

    def test_no_output_or_valid_before_full_monotonic_warmup(self):
        clock = StartupSensorClock()
        self.assertEqual(self.feed(clock, count=10), [])
        self.assertFalse(clock.active)
        self.assertIsNone(clock.offset_ns)
        self.assertFalse(clock.healthy(self.ROS + 999_000_000, self.MONO + 999_000_000))
        self.assertTrue(self.feed(clock, start=NS, count=1))

    def test_observed_live_age_ranges_pass_without_rebasing(self):
        for imu_age, lidar_age in ((455_000, 154_107_000), (25_340_000, 402_314_000)):
            with self.subTest(imu_age=imu_age, lidar_age=lidar_age):
                clock = StartupSensorClock()
                output = self.feed(clock, imu_age=imu_age, lidar_age=lidar_age)
                self.assertTrue(output)
                self.assertTrue(clock.healthy(self.ROS + NS, self.MONO + NS))
                self.assertEqual(clock.offset_ns, 0)
                self.assertEqual(clock.fault, "")
                self.assertTrue(all(self.ROS + NS - row.stamp_ns <= 500_000_000 for row in output))

    def test_release_only_latest_lidar_and_recent_imu_prefix_in_receipt_order(self):
        clock = StartupSensorClock()
        output = self.feed(clock)
        clouds = [row for row in output if row.sample.stream == "lidar"]
        imus = [row for row in output if row.sample.stream == "imu"]
        self.assertEqual(len(clouds), 1)
        self.assertEqual(clouds[0].sample.mono_ns, self.MONO + NS)
        self.assertLessEqual(imus[0].stamp_ns, clouds[0].stamp_ns)
        self.assertGreaterEqual(imus[-1].stamp_ns, clouds[0].stamp_ns)
        self.assertTrue(all(self.ROS + NS - row.stamp_ns <= 500_000_000 for row in output))
        self.assertEqual(clock.fault, "")

    def test_future_duplicate_and_reordered_startup_samples_restart_window(self):
        for source_dt, reason in ((NS, "future"), (498_000_000, "duplicate_or_reordered"),
                                  (400_000_000, "duplicate_or_reordered")):
            with self.subTest(reason=reason, source_dt=source_dt):
                clock = StartupSensorClock()
                self.assertEqual(self.feed(clock, count=6), [])
                self.assertEqual(clock.accept(self.packet("imu", dt=550_000_000,
                                                         source_dt=source_dt)), [])
                self.assertIn("imu_" + reason, clock.dropped)
                self.assertEqual(clock.fault, "")
                self.assertEqual(self.feed(clock, start=600_000_000, count=10), [])
                self.assertTrue(self.feed(clock, start=1_600_000_000, count=1))

    def test_no_data_and_wrong_epoch_deadline_are_explicit_and_latched(self):
        for native_epoch in (False, True):
            with self.subTest(native_epoch=native_epoch):
                clock = StartupSensorClock()
                self.assertFalse(clock.healthy(self.ROS, self.MONO))
                if native_epoch:
                    for i in range(10):
                        for stream in ("imu", "lidar"):
                            self.assertEqual(clock.accept(Sample(
                                stream, (12 + i) * NS, self.ROS + i * NS, self.MONO + i * NS,
                                (12 + i) * NS if stream == "lidar" else None)), [])
                self.assertFalse(clock.healthy(self.ROS + 10 * NS, self.MONO + 10 * NS))
                self.assertIn("startup timed out after 10s", clock.fault)
                self.assertIn("received=", clock.fault)
                self.assertIn("last_age_sec=", clock.fault)
                self.assertIn("epoch rebasing is unsupported", clock.fault)
                self.assertEqual(self.feed(clock, start=11 * NS), [])

    def test_both_stream_sample_minima_are_required(self):
        clock = StartupSensorClock(startup_min_lidar=20)
        self.assertEqual(self.feed(clock, count=19), [])
        self.assertFalse(clock.active)
        self.assertTrue(self.feed(clock, start=1_900_000_000, count=1))

    def test_stream_gap_restarts_warmup_instead_of_publishing_stale_prefix(self):
        clock = StartupSensorClock()
        self.assertEqual(self.feed(clock, count=6), [])
        self.assertFalse(clock.healthy(self.ROS + 1_100_000_000, self.MONO + 1_100_000_000))
        self.assertIn("stream_gap", clock.dropped)
        self.assertEqual(self.feed(clock, start=1_200_000_000, count=10), [])
        self.assertTrue(self.feed(clock, start=2_200_000_000, count=1))

    def test_clock_jump_is_latched_even_before_warmup(self):
        clock = StartupSensorClock()
        clock.accept(self.packet("imu", source_dt=-2_000_000))
        self.assertEqual(clock.accept(self.packet("imu", dt=10_000_000, ros_dt=NS)), [])
        self.assertIn("ROS clock jumped", clock.fault)
        self.assertEqual(self.feed(clock, start=2 * NS), [])

    def test_runtime_stale_and_duplicate_faults_remain_latched(self):
        for kind in ("stale", "duplicate"):
            with self.subTest(kind=kind):
                clock = self.ready()
                sample = (self.packet("lidar", dt=1_400_000_000, source_dt=850_000_000)
                          if kind == "stale" else
                          self.packet("imu", dt=1_010_000_000, source_dt=998_000_000))
                self.assertEqual(clock.accept(sample), [])
                self.assertIn("stale" if kind == "stale" else "reset", clock.fault)
                self.assertEqual(self.feed(clock, start=2 * NS), [])
                self.assertEqual(clock.offset_ns, 0)

    def test_runtime_timeout_is_not_returned_to_warmup(self):
        clock = self.ready()
        self.assertFalse(clock.healthy(self.ROS + 1_600_000_000, self.MONO + 1_600_000_000))
        self.assertIn("stale", clock.fault)
        self.assertTrue(clock.active)
        self.assertEqual(self.feed(clock, start=2 * NS), [])

    def test_startup_handover_keeps_valid_delayed_live_streams_open(self):
        clock = StartupSensorClock()
        output = []
        for i in range(241):
            dt = i * 5_000_000
            output.extend(clock.accept(self.packet('imu', dt=dt, source_dt=dt-2_000_000)))
            if i % 20 == 0:
                output.extend(clock.accept(self.packet('lidar', dt=dt,
                                                       source_dt=dt-450_000_000)))
        self.assertTrue(output)
        self.assertTrue(clock.active)
        for i in range(21):
            dt = 1_300_000_000 + i*100_000_000
            for stream, age in [('imu', 2_000_000), ('lidar', 450_000_000)]:
                sample = self.packet(stream, dt=dt, source_dt=dt-age)
                self.assertTrue(clock.accept(sample), clock.fault)
            self.assertTrue(clock.healthy(self.ROS+dt+90_000_000,
                                          self.MONO+dt+90_000_000), clock.fault)
        self.assertEqual(clock.fault, '')

    def test_invalid_startup_parameters_rejected(self):
        for kwargs in ({"startup_warmup_sec": 0}, {"startup_warmup_sec": float("nan")},
                       {"startup_timeout_sec": 1.0}, {"startup_min_imu": 0},
                       {"startup_min_lidar": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                StartupSensorClock(**kwargs)


if __name__ == "__main__":
    unittest.main()
