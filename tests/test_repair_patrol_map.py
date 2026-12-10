"""Offline repair keeps the surveyed archive and accepted goals intact."""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.patrol_map import PatrolMap, build_graph, write_map
from louti_bringup.patrol_mission_core import Mission

spec = importlib.util.spec_from_file_location('repair_patrol_map', ROOT/'scripts/repair_patrol_map.py')
repair_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair_tool)


class CachedMapRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'runtime/patrol/maps/indoor_stairs'
        lower = [[x, y, 0., 1.] for x in np.arange(-1.5, 1.5, .08)
                 for y in np.arange(-1., 1., .08)]
        upper = [[x, y, 3.20, 2.] for x in np.arange(5., 9., .08)
                 for y in np.arange(-1., 1., .08)]
        # More numerous lower stair returns must not win over the measured
        # standing clearance and real upper landing in the same XY area.
        decoy = [[x, y, 2.933, 3.] for x in np.arange(5., 9., .035)
                 for y in np.arange(-1., 1., .035)]
        cloud = np.array(lower+upper+decoy, dtype='f4')
        trace = np.vstack([[[x, 0., .294] for x in np.linspace(-1., 1., 40)],
                           [[x, 0., 3.460] for x in np.linspace(6., 8., 40)]])
        quaternions = np.tile([0., 0., 0., 1.], (len(trace), 1))
        floors = [dict(id='floor_1', label='一楼', z=0., body_z=.294, body_height=.294),
                  dict(id='floor_2', label='二楼', z=2.933, body_z=3.460, body_height=.527)]
        nodes, edges, node_floor = build_graph(cloud, trace, floors)
        lower_nodes = nodes[node_floor == 0]
        self.assertGreater(len(lower_nodes), 20)
        # Preserve a valid small legacy upper component, like the affected map.
        offset = len(nodes)
        nodes = np.vstack([nodes, [[6., 0., 3.460], [6.15, 0., 3.460]]])
        edges = np.vstack([edges, [[offset, offset+1]]]).astype(np.int32)
        node_floor = np.r_[node_floor, [1, 1]].astype(np.int16)
        metadata = {'name':'indoor_stairs', 'source_run':'runtime/elevator/old_run',
                    'calibration':{'imu_from_body':np.eye(4).tolist()},
                    'source_files':37, 'source_kind':'saved scan archive'}
        write_map(self.source, cloud, trace, quaternions, floors, nodes, edges, node_floor, metadata)
        self.original = PatrolMap(self.source)
        self.queue_dir = self.root/'runtime/patrol/queues'/self.original.map_id
        self.mission = Mission(self.original.map_id)
        selected = lower_nodes[np.argsort(np.linalg.norm(lower_nodes[:, :2], axis=1))[:2]]
        for index, position in enumerate(selected):
            self.mission.add(self.original.map_id,
                {'floor_id':'floor_1', 'position':position.tolist(), 'yaw':.2+index*.3})
        self.mission.index = 1
        self.queue = self.mission.save(self.queue_dir, 'last_session')
        self.original_bytes = {p:p.read_bytes() for p in [self.source/'map.npz',
                                                        self.source/'metadata.json', self.queue]}

    def run_repair(self, name='indoor_stairs_fixed'):
        with redirect_stdout(io.StringIO()):
            return repair_tool.repair(self.source, name, self.root)

    def assert_original_unchanged(self):
        for path, contents in self.original_bytes.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_real_cached_repair_preserves_archive_calibration_and_goal_progress(self):
        repaired = PatrolMap(self.run_repair())
        self.assert_original_unchanged()
        self.assertNotEqual(repaired.map_id, self.original.map_id)
        self.assertEqual(repaired.floors[0], self.original.floors[0])
        self.assertAlmostEqual(repaired.floors[1]['z'], 3.20, places=5)
        self.assertGreater(np.count_nonzero(repaired.node_floor == 1), 20)
        for attribute in ('cloud', 'trajectory', 'trajectory_quaternions'):
            np.testing.assert_array_equal(getattr(repaired, attribute), getattr(self.original, attribute))
        for key in ('calibration', 'source_run', 'source_files', 'source_kind'):
            self.assertEqual(repaired.metadata[key], self.original.metadata[key])
        self.assertEqual(repaired.metadata['max_goal_snap_m'], .50)
        self.assertEqual(repaired.metadata['repair_history'][-1]['source_map_id'], self.original.map_id)
        recovered = Mission(repaired.map_id)
        recovered.load(self.root/'runtime/patrol/queues'/repaired.map_id, 'recovered')
        self.assertEqual(recovered.index, 1)
        self.assertEqual(recovered.phase, 'paused')
        self.assertIsNone(recovered.session)
        self.assertIsNone(recovered.path)
        self.assertFalse(recovered.snapshot()['automatic_rearm'])
        for old, new in zip(self.mission.goals, recovered.goals):
            self.assertEqual(old.floor_id, new.floor_id)
            np.testing.assert_array_equal(old.position, new.position)
            self.assertAlmostEqual(old.yaw, new.yaw)

    def test_existing_destination_and_existing_recovered_queue_are_never_overwritten(self):
        destination = self.run_repair()
        new_map = PatrolMap(destination)
        existing_queue = self.root/'runtime/patrol/queues'/new_map.map_id/'recovered.json'
        before = existing_queue.read_bytes()
        with self.assertRaisesRegex(ValueError, '已存在'):
            self.run_repair()
        # Changing only the friendly name must not overwrite the same map's
        # existing queue, since the geometry-based map identifier is unchanged.
        with self.assertRaisesRegex(ValueError, 'recovered.*已存在'):
            self.run_repair('another_name')
        self.assertFalse((destination.parent/'another_name').exists())
        self.assertEqual(existing_queue.read_bytes(), before)
        self.assert_original_unchanged()

    def test_goal_that_requires_moving_more_than_four_centimetres_rejects_whole_repair(self):
        data = json.loads(self.queue.read_text())
        data['goals'][0]['position'][2] += .06
        self.queue.write_text(json.dumps(data))
        before = self.queue.read_bytes()
        with self.assertRaisesRegex(ValueError, '第 1 个原点位.*偏差'):
            self.run_repair()
        self.assertFalse((self.source.parent/'indoor_stairs_fixed').exists())
        self.assertEqual(self.queue.read_bytes(), before)

    def test_repair_must_preserve_first_floor_and_improve_supported_upper_cells(self):
        wrong = deepcopy(self.original.floors)
        wrong[0]['z'] += .01
        with patch.object(repair_tool.patrol_map, 'repair_floor_levels', return_value=wrong):
            with self.assertRaisesRegex(ValueError, '完整保留一楼'):
                self.run_repair()
        with patch.object(repair_tool.patrol_map, 'build_graph',
                          return_value=(self.original.nodes, self.original.edges, self.original.node_floor)):
            with self.assertRaisesRegex(ValueError, '覆盖没有改善'):
                self.run_repair()
        self.assertFalse((self.source.parent/'indoor_stairs_fixed').exists())
        self.assert_original_unchanged()

    def test_wrong_map_queue_and_symlink_source_are_rejected_without_outputs(self):
        data = json.loads(self.queue.read_text())
        data['map_id'] = '0'*64
        self.queue.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, '不属于当前地图'):
            self.run_repair()
        alias = self.source.parent/'alias'
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            repair_tool.repair(alias, 'indoor_stairs_fixed', self.root)
        self.assertFalse((self.source.parent/'indoor_stairs_fixed').exists())


if __name__ == '__main__':
    unittest.main()
