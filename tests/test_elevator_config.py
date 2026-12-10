"""Pure host-side tests: actual mount inversion, profile isolation, sensor fidelity."""
import ast
import hashlib
import importlib.util
import json
import math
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

    def generated(self, profile='mapping'):
        destination = prepare_elevator.prepare(self.root, profile=profile)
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

    def test_replay_reduces_live_work_without_changing_mount_clock_or_saved_inputs(self):
        destination, load = self.generated()
        mapping_files = {p.relative_to(destination): p.read_bytes()
                         for p in destination.rglob('*') if p.is_file()}
        hardware = {p: p.read_bytes() for p in self.local.iterdir() if p.is_file()}
        base_runtime = load('runtime/stairs.yaml')
        sensor = load('sensors/go2.yaml')
        driver = load('livox.json')
        _, load = self.generated('replay')
        runtime = load('runtime/stairs.yaml')
        self.assertEqual(runtime['pub']['lidar_frequency'], 10.)
        self.assertEqual(runtime['downsample']['point_filter_num'], 4)
        self.assertEqual(runtime['downsample']['adaptive']['target_points'], 10000.)
        self.assertEqual(runtime['downsample']['blind'], base_runtime['downsample']['blind'])
        self.assertEqual(runtime['downsample']['filter_size'], base_runtime['downsample']['filter_size'])
        self.assertEqual(runtime['estimator'], base_runtime['estimator'])
        self.assertFalse(runtime['pcd_save']['global_map_save_enable'])
        self.assertEqual(runtime['pcd_save']['every_n_frame_save'], -1)
        self.assertFalse(runtime['pub']['global_map_pub_enable'])
        self.assertFalse(runtime['pub']['ikdtree_pub_enable'])
        self.assertFalse(runtime['pub']['high_frequency_odom'])
        self.assertEqual(runtime['pub']['clouds_lidar_pub_every_n'], 10)
        logging = load('logging/default.yaml')['log']
        self.assertFalse(logging['file']['enabled'])
        self.assertTrue(all(not value['enabled'] for value in logging['file'].values()
                            if isinstance(value, dict) and 'enabled' in value))
        self.assertTrue(logging['console']['warn'])
        self.assertTrue(logging['console']['error'])
        self.assertEqual(load('sensors/go2.yaml'), sensor)
        self.assertEqual(load('livox.json'), driver)
        for path, contents in hardware.items():
            self.assertEqual(path.read_bytes(), contents)
        # Returning to mapping restores its complete original recording profile.
        self.generated()
        self.assertEqual(mapping_files, {p.relative_to(destination): p.read_bytes()
                                        for p in destination.rglob('*') if p.is_file()})

    def test_launch_drives_livox_at_the_generated_lio_frequency(self):
        path = ROOT / 'src/louti_bringup/launch/elevator.launch.py'
        tree = ast.parse(path.read_text())
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'driver_frequency')
        namespace = dict(Path=Path, yaml=yaml, math=math)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(path), 'exec'), namespace)
        for profile, expected in (('mapping', 20.), ('replay', 10.)):
            destination, _ = self.generated(profile)
            self.assertEqual(namespace['driver_frequency'](destination / 'runtime/stairs.yaml'), expected)
        for value in (0., float('nan'), 101.):
            runtime = destination / 'runtime/stairs.yaml'
            runtime.write_text(yaml.safe_dump({'pub': {'lidar_frequency': value}}))
            with self.assertRaises(ValueError):
                namespace['driver_frequency'](runtime)
        dictionaries = [n for n in ast.walk(tree) if isinstance(n, ast.Dict)]
        publish_values = [v for n in dictionaries for k, v in zip(n.keys, n.values)
                          if isinstance(k, ast.Constant) and k.value == 'publish_freq']
        self.assertEqual(len(publish_values), 1)
        self.assertIsInstance(publish_values[0], ast.Name)
        self.assertEqual(publish_values[0].id, 'frequency')

    def test_unknown_profile_is_rejected_without_writing_or_changing_hardware(self):
        before = {p: p.read_bytes() for p in self.local.iterdir()}
        with self.assertRaisesRegex(ValueError, 'mapping or replay'):
            self.generated('unsupported')
        self.assertEqual(before, {p: p.read_bytes() for p in self.local.iterdir()})
        self.assertFalse((self.local / 'elevator').exists())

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
