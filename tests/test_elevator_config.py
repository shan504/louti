"""Pure host-side tests: actual mount inversion, profile isolation, sensor fidelity."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_elevator', ROOT / 'scripts/prepare_elevator.py')
prepare_elevator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_elevator)


class ElevatorConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'indoor'
        self.local = self.root / 'config/local'
        self.local.mkdir(parents=True)
        shutil.copytree(ROOT / 'config/elevator', self.root / 'config/elevator')
        shutil.copy2(ROOT / 'config/fastlio.yaml', self.root / 'config/fastlio.yaml')
        self.mount = {'parent': 'base_link', 'child': 'mid360s', 'xyz': [.3, .2, .4],
                      'xyzw': [0., 0., 2 ** -.5, 2 ** -.5]}
        self.livox = {
            'lidar_summary_info': {'lidar_type': 8},
            'lidar_log_enable': True, 'lidar_log_cache_size_MB': 32,
            'lidar_log_path': '/old/read_only/logs',
            'Mid360s': {'lidar_net_info': {'cmd_data_port': 56100},
                       'host_net_info': [{'host_ip': '192.0.2.10', 'point_data_port': 56301}]},
            'lidar_configs': [{'ip': '192.0.2.20', 'pcl_data_type': 1, 'pattern_mode': 0,
                               'extrinsic_parameter': dict.fromkeys(('roll', 'pitch', 'yaw', 'x', 'y', 'z'), 0)}],
            'unrecognized_future_setting': {'preserve': [1, 2, 3]},
        }
        self.robot = {'body_from_lidar_file': '/project-config/local/body_from_lidar.json',
                      'livox_config_file': '/project-config/local/livox.json',
                      'fastlio_config_file': '/project-config/fastlio.yaml'}
        self.write('body_from_lidar.json', self.mount)
        self.write('livox.json', self.livox)
        self.write('robot.yaml', self.robot)

    def write(self, name, value):
        (self.local / name).write_text(json.dumps(value))

    def generated(self):
        destination = prepare_elevator.prepare(self.root)
        def load(name):
            return yaml.safe_load((destination / name).read_text())
        return destination, load

    def test_host_path_mapping_mount_inverse_and_unchanged_inputs(self):
        before = {p: hashlib.sha256(p.read_bytes()).digest() for p in self.local.iterdir()}
        destination, load = self.generated()
        offset = load('sensors/go2.yaml')['offset']
        np.testing.assert_allclose(offset['lidar_t_body'], [-.2, .3, -.4], atol=1e-12)
        np.testing.assert_allclose(offset['lidar_R_body'], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12)
        self.assertEqual(offset['imu_t_lidar'], [-.011, -.02329, .04412])
        for path, digest in before.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)
        first = {p.relative_to(destination): p.read_bytes() for p in destination.rglob('*') if p.is_file()}
        self.generated()
        self.assertEqual(first, {p.relative_to(destination): p.read_bytes() for p in destination.rglob('*') if p.is_file()})

    def test_tilted_mount_retains_full_three_dimensional_transform(self):
        axis = np.array([.2, .3, .1]); axis /= np.linalg.norm(axis)
        self.mount['xyzw'] = [*(axis * np.sin(.35)).tolist(), np.cos(.35)]
        self.write('body_from_lidar.json', self.mount)
        _, load = self.generated()
        output = load('sensors/go2.yaml')['offset']
        inverse = np.eye(4)
        inverse[:3, :3] = output['lidar_R_body']
        inverse[:3, 3] = output['lidar_t_body']
        actual = prepare_elevator.load_mount(self.local / 'body_from_lidar.json')
        np.testing.assert_allclose(actual @ inverse, np.eye(4), atol=1e-12)
        point = np.array([.5, .2, 1.4, 1.])
        np.testing.assert_allclose(actual @ inverse @ point, point, atol=1e-12)
        self.assertGreater(abs(inverse[2, 0]), .1)

    def test_stairs_topics_save_modes_and_logging_contract(self):
        _, load = self.generated()
        root = load('root_config.yaml')
        self.assertEqual(root['sensor_config'], 'sensors/go2.yaml')
        runtime = load('runtime/stairs.yaml')
        self.assertFalse(runtime['elevator']['enable'])
        self.assertFalse(runtime['elevator']['door_detector']['enable'])
        self.assertFalse(runtime['elevator']['strong_prior_enable'])
        self.assertFalse(runtime['wheel']['wheel_enable'])
        self.assertFalse(runtime['pub']['high_frequency_odom'])
        self.assertFalse(runtime['relocation']['relocation_enable'])
        self.assertFalse(runtime['pub']['global_map_pub_enable'])
        self.assertTrue(runtime['pcd_save']['global_map_save_enable'])
        self.assertEqual(runtime['pcd_save']['every_n_frame_save'], 1)
        self.assertEqual(runtime['downsample']['blind'], .35)
        self.assertEqual(runtime['pub']['lidar_frequency'], 20.)
        self.assertEqual(runtime['topic_pub']['odom_imu_topic_name'], '/louti/lio/odometry')
        self.assertTrue(all(value.startswith('/louti/elevator/') for key, value in runtime['topic_pub'].items()
                            if key != 'odom_imu_topic_name'))
        log = load('logging/default.yaml')
        self.assertEqual(log['log']['session_dir'], 'temp')
        self.assertFalse(any(log['visualize'].values()))
        self.assertFalse(log['log']['file']['raw_imu']['enabled'])
        self.assertTrue(log['log']['file']['trajectory']['enabled'])

    def test_driver_preserves_entire_hardware_profile_except_logging(self):
        _, load = self.generated()
        expected = dict(self.livox, lidar_log_enable=False, lidar_log_path='/runtime/elevator_sdk')
        self.assertEqual(load('livox.json'), expected)
        del self.livox['lidar_log_cache_size_MB']
        self.write('livox.json', self.livox)
        _, load = self.generated()
        self.assertEqual(load('livox.json')['lidar_log_cache_size_MB'], 0)

    def test_internal_extrinsic_mismatch_rejected_without_output(self):
        path = self.root / 'config/fastlio.yaml'
        doc = yaml.safe_load(path.read_text())
        doc['/**']['ros__parameters']['mapping']['extrinsic_T'][0] = .15
        path.write_text(yaml.safe_dump(doc))
        with self.assertRaisesRegex(ValueError, 'differs from pinned upstream'):
            self.generated()
        self.assertFalse((self.local / 'elevator').exists())

    def test_driver_mount_and_missing_profile_rejected_without_defaults(self):
        self.livox['lidar_configs'][0]['extrinsic_parameter']['yaw'] = 30
        self.write('livox.json', self.livox)
        with self.assertRaisesRegex(ValueError, 'Driver extrinsic must be identity'):
            self.generated()
        self.assertFalse((self.local / 'elevator').exists())
        (self.local / 'robot.yaml').unlink()
        with self.assertRaises(FileNotFoundError):
            self.generated()

    def test_no_writes_through_symlink_or_external_profile(self):
        external = Path(self.temp.name) / 'farm'
        external.mkdir()
        (self.local / 'elevator').symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.generated()
        self.assertEqual(list(external.iterdir()), [])
        (self.local / 'elevator').unlink()
        (external / 'mount.json').write_text(json.dumps(self.mount))
        self.robot['body_from_lidar_file'] = str(external / 'mount.json')
        self.write('robot.yaml', self.robot)
        with self.assertRaisesRegex(ValueError, 'imported into this repository'):
            self.generated()

    def test_templates_attribute_pin_and_contain_no_example_body_pose(self):
        for path in (ROOT / 'config/elevator').glob('*.yaml'):
            self.assertIn(prepare_elevator.UPSTREAM, path.read_text())
            self.assertIn('Upstream SHA256:', path.read_text())
        sensor = yaml.safe_load((ROOT / 'config/elevator/sensor.yaml').read_text())
        self.assertIsNone(sensor['offset']['lidar_t_body'])
        self.assertIsNone(sensor['offset']['lidar_R_body'])


if __name__ == '__main__':
    unittest.main()
