"""Cached graph refinement preserves surveyed data and never mutates old maps."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.patrol_map import PatrolMap, build_graph, write_map

spec = importlib.util.spec_from_file_location('refine_patrol_map', ROOT/'scripts/refine_patrol_map.py')
refine_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refine_tool)


class CachedMapRefineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root/'runtime/patrol/maps/original'
        lower = [[x, y, 0., 10.] for x in np.arange(-1.5, 1.51, .04)
                 for y in np.arange(-1.1, 1.11, .04)]
        upper = [[x, y, 3., 20.] for x in np.arange(3.5, 6.51, .04)
                 for y in np.arange(-1.1, 1.11, .04)]
        # A 2 cm margin changes real cells next to this wall without changing
        # either floor height or the physical robot footprint.
        wall = [[.62, y, z, 30.] for y in np.arange(-1.1, 1.11, .04)
                for z in np.arange(.12, .81, .04)]
        cloud = np.asarray(lower+upper+wall, dtype=np.float32)
        trajectory = np.vstack((np.column_stack((np.linspace(-.8, .2, 21), np.zeros(21), np.full(21, .4))),
                                np.column_stack((np.linspace(4., 5., 21), np.zeros(21), np.full(21, 3.4)))))
        quaternions = np.tile([0., 0., 0., 1.], (len(trajectory), 1))
        floors = [dict(id='floor_1', label='一楼', z=0., body_z=.4, body_height=.4),
                  dict(id='floor_2', label='二楼', z=3., body_z=3.4, body_height=.4)]
        nodes, edges, node_floor = build_graph(cloud, trajectory, floors,
            radius=.23, obstacle_inflation_m=0.)
        write_map(self.source, cloud, trajectory, quaternions, floors, nodes, edges, node_floor,
            {'name': 'original', 'calibration': {'imu_from_body': np.eye(4).tolist()},
             'source_run': 'runtime/elevator/original', 'source_files': 23,
             'footprint_radius_m': .23, 'obstacle_inflation_m': 0.})
        self.original = PatrolMap(self.source)
        self.queue = self.root/'runtime/patrol/queues'/self.original.map_id/'last_session.json'
        self.queue.parent.mkdir(parents=True)
        self.queue.write_text('{"untouched":"original goals"}\n')
        self.saved = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                      for path in (self.source/'metadata.json', self.source/'map.npz', self.queue)}

    def refine(self, name='refined', **kwargs):
        output = io.StringIO()
        with redirect_stdout(output):
            path = refine_tool.refine(self.source, name, self.root, **kwargs)
        return path, output.getvalue()

    def assert_original_unchanged(self):
        for path, original in self.saved.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original, str(path))

    def test_real_refinement_preserves_survey_and_adds_margin_to_original_physical_radius(self):
        with patch.object(refine_tool.patrol_map, 'build_graph', wraps=build_graph) as graph:
            path, output = self.refine()
        graph.assert_called_once()
        self.assertEqual(graph.call_args.kwargs, {'radius': .23, 'obstacle_inflation_m': .02})
        refined = PatrolMap(path)
        self.assert_original_unchanged()
        self.assertNotEqual(refined.map_id, self.original.map_id)
        self.assertEqual(refined.floors, self.original.floors)
        for attribute in ('cloud', 'trajectory', 'trajectory_quaternions'):
            np.testing.assert_array_equal(getattr(refined, attribute), getattr(self.original, attribute))
        for key in ('calibration', 'source_run', 'source_files', 'start_body_pose'):
            self.assertEqual(refined.metadata[key], self.original.metadata[key])
        self.assertEqual(refined.metadata['footprint_radius_m'], .23)
        self.assertEqual(refined.metadata['obstacle_inflation_m'], .02)
        history = refined.metadata['refine_history'][-1]
        self.assertEqual(history['source_map_id'], self.original.map_id)
        self.assertFalse(history['queues_migrated'])
        self.assertLess(np.count_nonzero(refined.node_floor == 0), np.count_nonzero(self.original.node_floor == 0))
        self.assertIn('0.230', output)
        self.assertIn('0.020', output)
        self.assertIn('0.250', output)
        self.assertFalse((self.root/'runtime/patrol/queues'/refined.map_id).exists())

    def test_disconnected_upstairs_does_not_discard_valid_graph_or_change_floor_detection(self):
        with patch.object(refine_tool.patrol_map, 'detect_floors', side_effect=AssertionError('No floor redetection')):
            path, output = self.refine()
        refined = PatrolMap(path)
        self.assertGreater(np.count_nonzero(refined.node_floor == 1), 20)
        self.assertTrue(refined.start_attachment_report()['attached'])
        self.assertIn('"floor_2": 0', output)
        self.assert_original_unchanged()

    def test_existing_destination_and_invalid_margin_never_overwrite(self):
        path, _ = self.refine()
        original = (path/'map.npz').read_bytes()
        with self.assertRaisesRegex(ValueError, '已存在'):
            self.refine()
        self.assertEqual((path/'map.npz').read_bytes(), original)
        for margin in (-.01, .11, float('nan'), float('inf'), True):
            with self.subTest(margin=margin), self.assertRaisesRegex(ValueError, '额外障碍膨胀'):
                self.refine('bad_margin', obstacle_inflation_m=margin)
        self.assertFalse((self.source.parent/'bad_margin').exists())
        self.assert_original_unchanged()

    def test_external_paths_symlinks_and_escaping_names_are_rejected(self):
        alias = self.source.parent/'alias'
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            refine_tool.refine(alias, 'refined', self.root)
        with self.assertRaisesRegex(ValueError, '当前室内项目'):
            refine_tool.refine(self.root.parent/'outside', 'refined', self.root)
        with self.assertRaisesRegex(ValueError, '地图名'):
            self.refine('../outside')
        self.assertFalse((self.source.parent/'refined').exists())
        self.assert_original_unchanged()

    def test_failed_staged_validation_leaves_no_partial_output(self):
        with patch.object(refine_tool.patrol_map.PatrolMap, 'start_attachment_report',
                          side_effect=ValueError('Invalid saved start metadata')):
            with self.assertRaisesRegex(ValueError, 'Invalid saved start'):
                self.refine()
        self.assertFalse((self.source.parent/'refined').exists())
        self.assertFalse(list(self.source.parent.glob('.refine-*')))
        self.assert_original_unchanged()


if __name__ == '__main__':
    unittest.main()
