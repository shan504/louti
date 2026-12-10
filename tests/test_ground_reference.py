"""A display origin must preserve stairs, all pose axes and source point bytes."""
from pathlib import Path
import sys
import tempfile
import unittest
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from ground_reference import GroundReference
from display_core import read_mesh


class GroundTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.ground = GroundReference(self.directory.name)
        self.session = str(uuid4())
        self.ground.set_session(self.session)
        self.vertices, _ = read_mesh(ROOT / 'visualization/assets/go2/standing.npz')
        self.pose = np.eye(4)
        self.pose[:3, 3] = [1., 2., -.15]

    def test_tilted_feet_ground_and_subsequent_stairs_keep_full_rigid_geometry(self):
        a = .18
        self.pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        original = self.pose.copy()
        self.ground.observe(self.pose, self.vertices, np.empty((0, 4)))
        floor = self.ground.z
        self.assertLess(floor, 0)
        world_mesh = self.vertices @ self.pose[:3, :3].T + self.pose[:3, 3]
        self.assertAlmostEqual((world_mesh[:, 2] - floor).min(), 0)
        upstairs = self.pose.copy()
        upstairs[2, 3] += 3.6
        self.ground.observe(upstairs, self.vertices, np.empty((0, 4)))
        self.assertEqual(self.ground.z, floor)
        display_from_world = np.eye(4)
        display_from_world[2, 3] = -floor
        drawn = display_from_world @ upstairs
        np.testing.assert_array_equal(drawn[:3, :3], upstairs[:3, :3])
        self.assertAlmostEqual(drawn[2, 3] - (self.pose[2, 3] - floor), 3.6)
        np.testing.assert_array_equal(self.pose, original)

    def test_nearby_floor_and_model_shift_together_without_using_low_outliers(self):
        sole = self.pose[2, 3] + self.vertices[:, 2].min()
        points = np.array([[x, y, sole - .05, 12.] for x in np.linspace(0, 2, 30)
                           for y in np.linspace(1, 3, 30)] + [[1., 2., -30., 99.]], dtype='f4')
        original = points.tobytes()
        self.ground.observe(self.pose, self.vertices, points)
        self.assertAlmostEqual(self.ground.z, sole - .05, places=5)
        self.assertEqual(points.tobytes(), original)
        self.assertGreater(sole - self.ground.z, 0.)
        np.testing.assert_allclose(points[:-1, 2] - self.ground.z, 0, atol=1e-6)

    def test_reference_survives_viewer_restart_upstairs_and_resets_for_new_session(self):
        self.ground.observe(self.pose, self.vertices, np.empty((0, 4)))
        restarted = GroundReference(self.directory.name)
        restarted.set_session(self.session)
        self.pose[2, 3] += 3.6
        restarted.observe(self.pose, self.vertices, np.empty((0, 4)))
        self.assertEqual(restarted.z, self.ground.z)
        restarted.set_session(str(uuid4()))
        self.assertIsNone(restarted.z)
        restarted.observe(self.pose, self.vertices, np.empty((0, 4)))
        self.assertAlmostEqual(restarted.z - self.ground.z, 3.6)

    def test_diagonal_wall_and_lower_step_do_not_set_initial_floor(self):
        sole = self.pose[2, 3] + self.vertices[:, 2].min()
        wall = [[t, t+1, z, 1.] for t in np.linspace(0, 2, 40)
                for z in np.linspace(sole-.09, sole-.06, 12)]
        step = [[x, y, sole-.18, 2.] for x in np.linspace(0, 2, 30)
                for y in np.linspace(1, 3, 30)]
        self.ground.observe(self.pose, self.vertices, np.array(wall + step))
        self.assertAlmostEqual(self.ground.z, sole)

    def test_no_reference_before_session_and_rejects_path_as_session(self):
        ground = GroundReference(self.directory.name)
        ground.observe(self.pose, self.vertices, np.empty((0, 4)))
        self.assertIsNone(ground.z)
        with self.assertRaises(ValueError):
            ground.set_session('../other')


if __name__ == '__main__':
    unittest.main()
