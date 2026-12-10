"""Stair body geometry must not flatten height/roll/pitch or add an IMU offset."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('stairs_display', Path(__file__).resolve().parents[1] / 'scripts/stairs_display.py')
display = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display)


class StairDisplayTests(unittest.TestCase):
    def test_body_pose_keeps_full_stair_pose(self):
        mount = display.transform([.22, -.03, .16], [0., 0., np.sin(.1), np.cos(.1)])
        rotation = np.array([.18, .25, -.06, .95])
        rotation /= np.linalg.norm(rotation)
        expected = display.transform([1.2, -.4, 2.7], rotation)
        lidar = expected @ mount
        result = display.lidar_to_body(lidar[:3, 3], display.matrix_quaternion(lidar[:3, :3]), mount)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        self.assertAlmostEqual(result[2, 3], 2.7)
        self.assertTrue(abs(result[2, 0]) > .1 and abs(result[2, 1]) > .1)


if __name__ == '__main__':
    unittest.main()
