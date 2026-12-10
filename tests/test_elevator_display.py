"""ROS-free regressions for Elevator-LIO's measured, bounded stair display."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    'elevator_display', ROOT / 'visualization/elevator_display.py')
display = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display)


def rows(points):
    return {row.tobytes() for row in np.asarray(points, dtype='<f4')}


class ElevatorDisplayTests(unittest.TestCase):
    def test_stair_heights_and_intensity_are_real_measurements_without_flattening(self):
        points = np.asarray([
            [step * .25 + x * .012, y * .012,
             1.2 + step * .18 + y * .003, step * 10 + x + y / 10]
            for step in range(12) for x in range(8) for y in range(8)
        ], dtype='<f4')
        original = points.copy()
        cloud = display.ElevatorDenseCloud()
        cloud.add(points, 1.)
        out = cloud.snapshot(2.)
        self.assertTrue(rows(out) <= rows(original))
        self.assertGreater(np.ptp(out[:, 2]), 1.9)
        self.assertGreater(len(np.unique(out[:, 2])), 12)
        np.testing.assert_array_equal(points, original)
        self.assertEqual(cloud.display.anchors, {})

    def test_old_route_remains_after_long_time_and_new_distant_scans(self):
        cloud = display.ElevatorDenseCloud()
        first = np.array([[0., 0., .18, 7.], [.2, .1, .36, 9.]], dtype='<f4')
        later = np.array([[20., 3., 3.6, 11.], [21., 4., 3.78, 15.]], dtype='<f4')
        cloud.add(first, 0.)
        cloud.add(later, 3600.)
        self.assertEqual(rows(cloud.snapshot(7200.)), rows(np.vstack((first, later))))
        cloud.clear()
        self.assertEqual(cloud.count, 0)
        self.assertEqual(len(cloud.snapshot(7201.)), 0)

    def test_full_route_hash_retention_stays_bounded_and_uses_measured_xyz(self):
        cloud = display.ElevatorDenseCloud(max_points=128)
        i = np.arange(10000, dtype=np.float32)
        points = np.column_stack((i * .03, np.sin(i) * .1,
                                  np.floor(i / 500) * .18, i % 255)).astype('<f4')
        for offset in range(0, len(points), 250):
            cloud.add(points[offset:offset + 250], float(offset))
            self.assertLessEqual(cloud.count, 128)
            self.assertLessEqual(len(cloud.display.points), 128)
        out = cloud.snapshot(100000.)
        self.assertGreater(len(out), 0)
        self.assertLessEqual(len(out), 128)
        self.assertTrue(rows(out) <= rows(points))
        self.assertLess(out[:, 0].min(), 30.)
        self.assertGreater(out[:, 0].max(), 270.)
        self.assertGreater(np.ptp(out[:, 2]), 2.5)

    def test_ros2_factory_uses_separate_node_and_bounded_display_cadence(self):
        with patch.dict(sys.modules, {'indoor_display': SimpleNamespace(
                IndoorDisplay=lambda **kwargs: kwargs)}):
            options = display.create_display_node()
        self.assertEqual(options['node_name'], 'louti_elevator_display')
        self.assertEqual(options['input_decode_hz'], 10.)
        self.assertEqual(options['cloud_publish_sec'], 3.5)
        self.assertIsInstance(options['clouds'], display.ElevatorDenseCloud)
        self.assertEqual(options['clouds'].max_points, 450000)
        self.assertFalse(options['cloud_status']['pose_graph_reprojection'])
        self.assertFalse(options['cloud_status']['terrain_flattening'])

    def test_patrol_model_only_factory_skips_dense_store_allocation(self):
        with patch.dict(sys.modules, {'indoor_display': SimpleNamespace(
                IndoorDisplay=lambda **kwargs: kwargs)}), patch.object(display, 'ElevatorDenseCloud',
                    side_effect=AssertionError('Dense store must not be allocated')):
            options = display.create_display_node(patrol=True, live_cloud=False)
        self.assertTrue(options['require_map_localization'])
        self.assertFalse(options['live_cloud'])
        self.assertIsNone(options['clouds'])


if __name__ == '__main__':
    unittest.main()
