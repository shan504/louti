#!/usr/bin/env python3
"""Check Humble serialization and a bounded, isolated raw-bytes loopback.

Run once per installed RMW with the corresponding RMW_IMPLEMENTATION set.
The loopback uses only synthetic test topics, domain 197 and localhost; no
actual sensor topics or actuator interface. Docker runs with --network none.
"""
import os
import time
import unittest

import rclpy
from rclpy.serialization import deserialize_message, serialize_message
from livox_ros_driver2.msg import CustomMsg, CustomPoint
from sensor_msgs.msg import Imu
from louti_bringup.sensor_clock import (NS, AlignedSample, Sample, aligned_message,
                                       serialized_sensor_stamp)


class HumbleSerializationTests(unittest.TestCase):
    STAMP = 1_800_000_000 * NS + 123456789

    def verify(self, original, stream):
        raw = serialize_message(original)
        self.assertIsInstance(raw, bytes)
        stamp, timebase = serialized_sensor_stamp(raw, stream)
        self.assertEqual(stamp, self.STAMP)
        self.assertEqual(timebase, self.STAMP if stream == "lidar" else None)
        sample = Sample(stream, stamp, stamp + 10_000_000, NS, timebase, raw)
        forwarded = aligned_message(AlignedSample(sample, stamp, timebase))
        self.assertIs(forwarded, raw)
        self.assertEqual(forwarded, raw)
        self.assertEqual(deserialize_message(forwarded, type(original)), original)
        return raw

    def messages(self, frame, count=3):
        cloud = CustomMsg()
        cloud.header.stamp.sec, cloud.header.stamp.nanosec = divmod(self.STAMP, NS)
        cloud.header.frame_id = frame
        cloud.timebase = self.STAMP
        cloud.lidar_id = 1
        cloud.point_num = count
        for i in range(count):
            point = CustomPoint()
            point.offset_time = 50_000 * i
            point.x, point.y, point.z = .125, -1.25, 2.5
            point.reflectivity, point.tag, point.line = 7, 16, i % 4
            cloud.points.append(point)
        imu = Imu()
        imu.header.stamp.sec, imu.header.stamp.nanosec = divmod(self.STAMP, NS)
        imu.header.frame_id = frame
        imu.orientation.w = 1.0
        imu.angular_velocity.x = .125
        imu.linear_acceleration.z = 1.0
        imu.orientation_covariance = [float(i) for i in range(9)]
        return cloud, imu

    def test_actual_humble_messages_across_header_alignment_boundaries(self):
        for frame in ["x" * length for length in range(32)] + ["雷达_IMU", "louti_lidar", "livox_frame"]:
            with self.subTest(frame=frame):
                cloud, imu = self.messages(frame)
                self.verify(cloud, "lidar")
                self.verify(imu, "imu")

    def test_empty_and_large_point_sequences_are_preserved(self):
        for count in (0, 1, 2, 10000):
            with self.subTest(count=count):
                cloud, _ = self.messages("louti_lidar", count)
                self.verify(cloud, "lidar")

    def test_real_serialization_truncation_is_rejected(self):
        cloud, imu = self.messages("abc", 3)
        raw_cloud = serialize_message(cloud)
        raw_imu = serialize_message(imu)
        # Drop eight bytes so any permitted DDS trailing padding cannot hide
        # loss of a real field. Prefix/string/timebase truncations are explicit.
        for payload, stream in ((raw_cloud[:-8], "lidar"), (raw_imu[:-8], "imu"),
                                (raw_cloud[:18], "lidar"), (raw_cloud[:24], "lidar")):
            with self.subTest(stream=stream, size=len(payload)), self.assertRaises(ValueError):
                serialized_sensor_stamp(payload, stream)

    def test_actual_raw_subscription_and_publish_bytes_loopback(self):
        self.assertEqual(os.environ.get("ROS_DOMAIN_ID"), "197", "Loopback requires test domain 197")
        self.assertEqual(os.environ.get("ROS_LOCALHOST_ONLY"), "1", "Loopback requires localhost isolation")
        rclpy.init(args=[])
        node = rclpy.create_node("louti_serialization_loopback")
        expected, _ = self.messages("loopback_雷达", 7)
        received, forwarded_bytes, failures = [], [], []
        source = node.create_publisher(CustomMsg, "/serialization_loopback/source", 10)
        relay = node.create_publisher(CustomMsg, "/serialization_loopback/relay", 10)

        def raw_receive(raw):
            try:
                self.assertIsInstance(raw, bytes)
                stamp, timebase = serialized_sensor_stamp(raw, "lidar")
                self.assertEqual((stamp, timebase), (self.STAMP, self.STAMP))
                sample = Sample("lidar", stamp, stamp, NS, timebase, raw)
                output = aligned_message(AlignedSample(sample, stamp, timebase))
                self.assertIs(output, raw)
                forwarded_bytes.append(output)
                relay.publish(output)  # Exercise Humble's real publish_raw API.
            except Exception as exc:
                failures.append(exc)

        raw_sub = node.create_subscription(CustomMsg, "/serialization_loopback/source",
                                           raw_receive, 10, raw=True)
        typed_sub = node.create_subscription(CustomMsg, "/serialization_loopback/relay",
                                             received.append, 10)
        deadline = time.monotonic() + 8.0
        next_publish = 0.0
        try:
            while not received and not failures and time.monotonic() < deadline:
                now = time.monotonic()
                if (now >= next_publish and source.get_subscription_count() >= 1 and
                        relay.get_subscription_count() >= 1):
                    source.publish(expected)
                    next_publish = now + .05
                rclpy.spin_once(node, timeout_sec=.02)
            if failures:
                raise failures[0]
            self.assertTrue(received, "No typed loopback received within 8 seconds")
            self.assertTrue(forwarded_bytes, "raw=True callback was not exercised")
            self.assertEqual(received[0], expected)
            self.assertEqual(deserialize_message(forwarded_bytes[0], CustomMsg), expected)
        finally:
            node.destroy_subscription(raw_sub)
            node.destroy_subscription(typed_sub)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    print("Testing actual Humble serialization, RMW=" + os.environ.get("RMW_IMPLEMENTATION", "default"),
          flush=True)
    unittest.main(verbosity=2)
