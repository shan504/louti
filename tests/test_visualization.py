"""Display-only bounds/decoding checks; these do not validate physical LIO."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from display_core import RollingCloud, decode_cloud, read_mesh


def display_method(name, namespace):
    """Execute the real callback without requiring ROS in this pure test job."""
    source = ast.parse((ROOT / 'visualization/indoor_display.py').read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'IndoorDisplay')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<display-callback>', 'exec'), namespace)
    return namespace[name]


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

    def test_replay_layout_contains_saved_map_model_route_and_only_three_actions(self):
        layout=json.loads((ROOT/'visualization/foxglove_replay.json').read_text())
        panels=layout['configById']
        views=[panel for key,panel in panels.items() if key.startswith('3D!')]
        self.assertEqual(len(views),1)
        self.assertNotIn('publish',views[0])
        self.assertEqual(set(views[0]['topics']),{'/louti/patrol/map_cloud',
            '/louti/visualization/go2_model','/louti/patrol/route'})
        actions=[panel for key,panel in panels.items() if key.startswith('Publish!')]
        self.assertEqual({json.loads(panel['value'])['data'] for panel in actions},{'start','pause','cancel'})
        self.assertTrue(all(panel['topicName']=='/louti/patrol/action' for panel in actions))
        paths={panel.get('messagePath') for panel in panels.values()}
        self.assertIn('/louti/patrol/ui_state.data',paths)
        self.assertIn('/louti/patrol/ui_feedback.data',paths)

    def test_latest_raw_cloud_is_decoded_only_by_processing_timer(self):
        decoded = []
        msg = SimpleNamespace(header=SimpleNamespace(frame_id='louti_world',
                              stamp=SimpleNamespace(sec=1, nanosec=0)))
        namespace = {'time': SimpleNamespace(monotonic=lambda: 1.), 'copy': copy,
                     'PointCloud2': object, 'WORLD': 'louti_world',
                     'deserialize_message': lambda raw, _: decoded.append(raw) or msg,
                     'decode_cloud': lambda _: self.points}
        receive = display_method('cloud', namespace)
        process = display_method('process_cloud', namespace)
        node = SimpleNamespace(pending_cloud=None, cloud_stamp=None, live_cloud=True,
                               ground=None, clouds=RollingCloud(max_points=100000))
        receive(node, b'old')
        receive(node, b'new')
        self.assertEqual(decoded, [])
        process(node)
        process(node)
        self.assertEqual(decoded, [b'new'])
        np.testing.assert_equal(node.clouds.snapshot(1), self.points)

    def test_model_only_callbacks_never_decode_or_accumulate_clouds(self):
        def forbidden(*args, **kwargs):
            self.fail('Model-only display tried to process a point cloud')
        namespace = {'time': SimpleNamespace(monotonic=forbidden),
                     'deserialize_message': forbidden, 'decode_cloud': forbidden}
        node = SimpleNamespace(live_cloud=False, pending_cloud=None, clouds=None)
        display_method('cloud', namespace)(node, b'ignored')
        self.assertIsNone(node.pending_cloud)
        node.pending_cloud = (b'old', 1.)
        display_method('process_cloud', namespace)(node)
        display_method('draw_cloud', namespace)(node)
        self.assertIsNone(node.pending_cloud)

    def test_model_only_constructor_has_no_cloud_subscription_store_or_timers(self):
        source = ast.parse((ROOT/'visualization/indoor_display.py').read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'IndoorDisplay')
        class Marker:
            TRIANGLE_LIST, ADD = 11, 0
            def __init__(self):
                self.header = SimpleNamespace()
                self.scale = SimpleNamespace()
                self.pose = SimpleNamespace(orientation=SimpleNamespace())
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'robot.yaml'
            lio = Path(directory)/'lio.yaml'
            config.write_text(yaml.safe_dump({'fastlio_config_file': str(lio), 'body_from_lidar_file': 'mount.json'}))
            lio.write_text(yaml.safe_dump({'/**': {'ros__parameters': {'mapping': {'extrinsic_T': [0,0,0], 'extrinsic_R': np.eye(3).reshape(-1).tolist()}}}}))
            class Node:
                def __init__(self, name):
                    self.subscriptions, self.timers, self.publishers = [], [], []
                def declare_parameter(self, *_args):
                    return SimpleNamespace(value=str(config))
                def create_subscription(self, msg, topic, callback, *args, **kwargs):
                    self.subscriptions.append(topic)
                def create_publisher(self, msg, topic, *args, **kwargs):
                    self.publishers.append(topic)
                    return SimpleNamespace(publish=lambda *_: None)
                def create_timer(self, period, callback):
                    self.timers.append(callback.__name__)
                def get_logger(self):
                    return SimpleNamespace(info=lambda *_: None)
            allocations = []
            def cloud_store(**kwargs):
                allocations.append(kwargs)
                return RollingCloud(**kwargs)
            namespace = {'Node': Node, 'Path': Path, 'yaml': yaml, 'np': np, '__file__': str(ROOT/'visualization/indoor_display.py'),
                'load_mount': lambda _: None, 'imu_from_lidar': lambda *_: None,
                'RollingCloud': cloud_store, 'read_mesh': lambda _: (np.zeros((0,3)), np.zeros((0,4))),
                'Marker': Marker, 'Point': SimpleNamespace, 'ColorRGBA': SimpleNamespace,
                'serialize_message': lambda _: b'mesh', 'PREFIX': '/louti/visualization/', 'MODEL_FRAME': 'louti_visual_body',
                'QoSProfile': lambda **kw: kw, 'DurabilityPolicy': SimpleNamespace(TRANSIENT_LOCAL=1),
                'ReliabilityPolicy': SimpleNamespace(BEST_EFFORT=1), 'qos_profile_sensor_data': object(),
                'PointCloud2': object, 'Odometry': object, 'Bool': object, 'String': object, 'TFMessage': object}
            exec(compile(ast.Module(body=[cls], type_ignores=[]), '<display-class>', 'exec'), namespace)
            model_only = namespace['IndoorDisplay'](live_cloud=False, require_map_localization=True)
            self.assertEqual(allocations, [])
            self.assertIsNone(model_only.clouds)
            self.assertNotIn('/louti/lio/cloud_registered', model_only.subscriptions)
            self.assertNotIn('/louti/visualization/dense_cloud', model_only.publishers)
            self.assertIn('/louti/lio/odometry', model_only.subscriptions)
            self.assertIn('/louti/patrol/localization_valid', model_only.subscriptions)
            self.assertIn('/louti/visualization/go2_model', model_only.publishers)
            self.assertIn('/louti/visualization/tf', model_only.publishers)
            self.assertEqual(model_only.timers, ['draw_model'])
            mapping = namespace['IndoorDisplay']()
            self.assertEqual(len(allocations), 1)
            self.assertIn('/louti/lio/cloud_registered', mapping.subscriptions)
            self.assertEqual(mapping.timers, ['draw_model', 'process_cloud', 'draw_cloud'])

    def test_mesh_changes_immediately_but_is_not_resent_each_pose_tick(self):
        sent, subscribers = [], [1]
        node = SimpleNamespace(last_mesh_state=None, last_mesh_publish=0., model_subscribers=0,
            models={False: b'red-mesh', True: b'normal-mesh'},
            model_pub=SimpleNamespace(get_subscription_count=lambda: subscribers[0], publish=sent.append))
        refresh = display_method('refresh_mesh', {})
        for now in np.arange(0., 29., .5):
            refresh(node, False, float(now))
        self.assertEqual(sent, [b'red-mesh'])
        refresh(node, True, 29.)
        self.assertEqual(sent[-1], b'normal-mesh')
        subscribers[0] = 2
        refresh(node, True, 29.5)
        self.assertEqual(len(sent), 3)
        refresh(node, True, 59.5)
        self.assertEqual(len(sent), 4)

    def test_ground_tf_precedes_historical_clouds_and_shifts_whole_world(self):
        sent = []
        node = SimpleNamespace(ground=SimpleNamespace(z=-.55),
                               ground_pub=SimpleNamespace(publish=sent.append))
        def make_tf():
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)),
                transform=SimpleNamespace(translation=SimpleNamespace(x=0., y=0., z=0.),
                                          rotation=SimpleNamespace(x=0., y=0., z=0., w=0.)))
        publish = display_method('publish_ground', {'WORLD': 'louti_world', 'GROUND': 'louti_ground',
            'TransformStamped': make_tf, 'TFMessage': lambda **kw: SimpleNamespace(**kw)})
        publish(node)
        tf = sent[0].transforms[0]
        self.assertEqual((tf.header.frame_id, tf.child_frame_id), ('louti_world', 'louti_ground'))
        self.assertEqual((tf.header.stamp.sec, tf.header.stamp.nanosec), (0, 0))
        self.assertEqual(tf.transform.translation.z, -.55)
        self.assertEqual(tf.transform.rotation.w, 1.)


if __name__ == '__main__':
    unittest.main()
