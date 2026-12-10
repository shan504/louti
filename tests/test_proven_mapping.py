"""Validate isolated proven-mapper copies without ROS, network or hardware."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor/farm_noetic'
sys.path.insert(0, str(VENDOR))


class ProvenMappingTests(unittest.TestCase):
    def test_copy_manifest_and_syntax_match_fixed_source_snapshot(self):
        manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
        self.assertEqual(manifest['source_repository'], 'https://github.com/shan504/liosam')
        self.assertEqual(manifest['source_commit'], '3e983595610eb91096babf836774110aa48463ff')
        self.assertEqual(len(manifest['files']), 18)
        for row in manifest['files']:
            with self.subTest(file=row['destination']):
                path = VENDOR / row['destination']
                self.assertEqual(path.parent, VENDOR)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['copied_sha256'])
                self.assertRegex(row['source_sha256'], r'^[0-9a-f]{64}$')
                if not row['changes']:
                    self.assertEqual(row['source_sha256'], row['copied_sha256'])
                if path.suffix == '.py':
                    ast.parse(path.read_text(), filename=str(path))
        self.assertFalse(list(VENDOR.glob('*.sh')))

    def test_transitive_local_modules_import_without_ros_or_farm_paths(self):
        manifest = json.loads((VENDOR / 'SOURCE_MANIFEST.json').read_text())
        modules = [Path(row['destination']).stem for row in manifest['files']
                   if row['destination'].endswith('.py')]
        for name in modules:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                self.assertEqual(Path(module.__file__).resolve().parent, VENDOR.resolve())
        self.assertTrue((VENDOR / 'mount_setup.py').is_file())

    def test_dense_archive_cannot_default_or_escape_to_farm(self):
        from dense_map import indoor_archive_path
        expected = ROOT / 'runtime/stairs/run_test/dense'
        self.assertEqual(indoor_archive_path(expected), expected.resolve())
        for path in (ROOT / 'runtime/stairs', ROOT / 'runtime/farm', '/tmp/farm/dense'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                indoor_archive_path(path)
        source = (VENDOR / 'dense_map.py').read_text()
        self.assertIn("if surveyed:\n        raise ValueError", source)
        self.assertIn('Indoor mapping requires an explicit ~archive_dir', source)
        self.assertNotIn('go2_dense_runs', source)

    def test_full_xyz_and_rotation_survive_native_seed_and_dense_transform(self):
        from native_lio_seed import native_sensor
        from dense_map import transform
        angle = np.deg2rad(20.)
        q = np.array([0., np.sin(angle/2), 0., np.cos(angle/2)])
        body = np.r_[[1., 2., 3.], q]
        mount = np.array([.2, 0., .1, 0., 0., 0., 1.])
        sensor = native_sensor([(100, body)], 100, mount)
        self.assertGreater(sensor[2], 3.)
        np.testing.assert_allclose(sensor[3:], q, atol=1e-12)
        points = np.array([[0., 0., 0., 1.], [0., 0., .2, 2.], [0., 0., .4, 3.]], dtype=np.float32)
        world = transform(points, sensor)
        self.assertGreater(np.ptp(world[:, 2]), .35)
        np.testing.assert_allclose(world[:, 3], points[:, 3])

    def test_three_proven_nodes_and_explicit_indoor_configuration(self):
        launch = ET.parse(VENDOR / 'go2_lio_nodes.launch').getroot()
        types = {node.attrib['type'] for node in launch.findall('node')}
        self.assertEqual(types, {'lio_sam_imageProjection', 'lio_sam_featureExtraction', 'lio_sam_mapOptmization'})
        self.assertIn("os.environ['LOUTI_NATIVE_LEASE']", (VENDOR / 'native_odom.py').read_text())
        self.assertIn('type=Path, required=True', (VENDOR / 'mount_setup.py').read_text())
        for name in ('native_cloud.py', 'native_lio_seed.py'):
            self.assertIn('os.environ["GO2_BODY_FROM_LIDAR"]', (VENDOR / name).read_text())
            self.assertNotIn('~/.config/go2/body_from_lidar.json', (VENDOR / name).read_text())


if __name__ == '__main__':
    unittest.main()
