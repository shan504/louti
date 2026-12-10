"""Display-only bounds/decoding checks; these do not validate physical LIO."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from display_core import RollingCloud, decode_cloud, read_mesh


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.points = np.arange(40, dtype=np.float32).reshape(10, 4)

    def cloud(self, endian='<'):
        raw = np.zeros(80, dtype='u1')
        rows = np.ndarray((2, 2, 4), dtype=endian+'f4', buffer=raw,
                          strides=(40, 16, 4))
        rows[:] = self.points[:4].reshape(2, 2, 4)
        return SimpleNamespace(
            fields=[SimpleNamespace(name=name, offset=i*4, count=1, datatype=7)
                    for i, name in enumerate(('x', 'y', 'z', 'intensity'))],
            is_bigendian=endian == '>', point_step=16, row_step=40,
            width=2, height=2, data=raw.tobytes())

    def test_point_and_age_bounds_preserve_measured_coordinates(self):
        window = RollingCloud(seconds=3, max_points=7)
        window.add(self.points[:5], 0)
        window.add(self.points[5:], 1)
        np.testing.assert_equal(window.snapshot(1), self.points[-7:])
        self.assertEqual(window.count, 7)
        np.testing.assert_equal(window.snapshot(3.1), self.points[5:])
        self.assertEqual(window.count, 5)
        self.assertEqual(len(window.snapshot(4.1)), 0)
        window.add(self.points, 5)
        np.testing.assert_equal(window.snapshot(5), self.points[-7:])
        window.clear()
        self.assertEqual(window.count, 0)

    def test_padded_organized_cloud_both_byte_orders(self):
        for endian in ('<', '>'):
            with self.subTest(endian=endian):
                np.testing.assert_equal(decode_cloud(self.cloud(endian)), self.points[:4])

    def test_rejects_truncated_or_overlapping_rows(self):
        msg = self.cloud()
        msg.data = msg.data[:20]
        with self.assertRaises(ValueError):
            decode_cloud(msg)
        msg = self.cloud()
        msg.row_step = 30
        with self.assertRaises(ValueError):
            decode_cloud(msg)

    def test_nonfinite_coordinates_are_discarded_not_replaced(self):
        msg = self.cloud()
        raw = bytearray(msg.data)
        np.ndarray((1,), dtype='<f4', buffer=raw, offset=0)[0] = np.nan
        msg.data = raw
        np.testing.assert_equal(decode_cloud(msg), self.points[1:4])

    def test_standing_mesh_and_fixed_world_layout(self):
        points, colors = read_mesh(ROOT / 'visualization/assets/go2/standing.npz')
        self.assertEqual(points.shape, (len(colors), 3))
        self.assertGreater(len(points), 0)
        layout = json.loads((ROOT / 'visualization/foxglove.json').read_text())
        view = layout['configById']['3D!louti']
        self.assertEqual(view['fixedFrame'], 'louti_world')
        self.assertEqual(view['followMode'], 'follow-none')
        self.assertFalse(view['topics']['/louti/lio/cloud_registered']['visible'])
        self.assertEqual(layout['configById']['RawMessages!clock']['topicPath'],
                         '/louti/sensor_clock_valid')


if __name__ == '__main__':
    unittest.main()
