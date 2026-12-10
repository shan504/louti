"""PCD fidelity, true floor elevations and conservative connected stair routes."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
from louti_bringup.patrol_map import (PatrolMap, build_graph, detect_floors, discover_clouds,
    load_calibration, load_cloud_archive, load_trajectory, map_digest, read_pcd, repair_floor_levels, write_map)


def write_pcd(path, points, encoding='binary', extra=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype='<f4')
    fields = 'x y z intensity padding' if extra else 'x y z intensity'
    suffix = ' 4' if extra else ''
    header = (f'# test PCD\nVERSION .7\nFIELDS {fields}\nSIZE 4 4 4 4{suffix}\n'
              f'TYPE F F F F{" U" if extra else ""}\nCOUNT 1 1 1 1{" 1" if extra else ""}\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA {encoding}\n')
    if extra:
        dtype = np.dtype([('xyzi', '<f4', (4,)), ('padding', '<u4')])
        rows = np.zeros(len(points), dtype=dtype)
        rows['xyzi'] = points
        payload = rows.tobytes()
    elif encoding == 'ascii':
        payload = ('\n'.join(' '.join(str(float(x)) for x in p) for p in points)+'\n').encode()
    else:
        payload = points.tobytes()
    path.write_bytes(header.encode()+payload)


class PatrolMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_binary_extra_fields_ascii_and_truncation(self):
        points = np.array([[1.2, -.4, .18, 7], [1.3, -.1, 3.7, 23]], dtype='f4')
        for encoding, extra in [('binary', False), ('binary', True), ('ascii', False)]:
            path = self.root / f'{encoding}{extra}.pcd'
            write_pcd(path, points, encoding, extra)
            np.testing.assert_allclose(read_pcd(path), points)
            path.write_bytes(path.read_bytes()[:-5])
            with self.assertRaises(ValueError):
                read_pcd(path)

    def test_compressed_and_field_array_rejected(self):
        path = self.root / 'bad.pcd'
        write_pcd(path, [[0, 0, 0, 1]])
        path.write_bytes(path.read_bytes().replace(b'DATA binary', b'DATA binary_compressed'))
        with self.assertRaisesRegex(ValueError, 'encoding'):
            read_pcd(path)
        write_pcd(path, [[0, 0, 0, 1]])
        path.write_bytes(path.read_bytes().replace(b'COUNT 1 1 1 1', b'COUNT 2 1 1 1'))
        with self.assertRaisesRegex(ValueError, 'scalar'):
            read_pcd(path)

    def test_archive_prefers_full_scan_frames_over_sparse_merged(self):
        run = self.root / 'run'
        a = np.column_stack((np.arange(120)*.1, np.zeros(120), np.zeros(120), np.arange(120)))
        write_pcd(run / 'pcd/20261210-120000/1234.000000000.pcd', a)
        write_pcd(run / 'pcd/stairs_keypoints.pcd', [[900, 900, 900, 1]])
        paths, mode = discover_clouds(run)
        self.assertEqual(len(paths), 1)
        self.assertIn('scan frames', mode)
        cloud, metadata = load_cloud_archive(run)
        self.assertLess(cloud[:, 0].max(), 20.)
        self.assertEqual(metadata['source_files'], 1)

    def make_trajectory(self):
        run = self.root / 'run'
        (run / 'config/sensors').mkdir(parents=True)
        sensor = {'offset': {'imu_t_lidar': [.1, 0, .05], 'imu_R_lidar': np.eye(3).tolist(),
                             'lidar_t_body': [-.2, 0, -.15], 'lidar_R_body': np.eye(3).tolist()}}
        (run / 'config/sensors/go2.yaml').write_text(yaml.safe_dump(sensor))
        path = run / 'logs/20261210/state/post_state.csv'
        path.parent.mkdir(parents=True)
        with path.open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time','x','y','z','qx','qy','qz','qw','Ez'])
            for i in range(5):
                writer.writerow([100+i*.1, .02*i, 0, 1., 0, 0, 0, 1, .3])
        return run, path

    def test_saved_calibration_and_elevator_height_applied_to_body_csv(self):
        run, path = self.make_trajectory()
        before = path.read_bytes()
        xyz, quat, stamps, source = load_trajectory(run)
        np.testing.assert_allclose(xyz[0], [-.1, 0, 1.2])
        np.testing.assert_allclose(quat[0], [0, 0, 0, 1])
        self.assertEqual(source, 'logs/20261210/state/post_state.csv')
        self.assertEqual(path.read_bytes(), before)
        np.testing.assert_allclose(np.asarray(load_calibration(run)['imu_from_body'])[:3, 3], [-.1, 0, -.1])
        path.write_bytes(before.replace(b'100.1', b'100.0'))
        with self.assertRaisesRegex(ValueError, 'increase'):
            load_trajectory(run)

    def make_stacked_map(self, connect=True):
        cloud = np.array([[x, y, z, 5] for z in (0., 3.)
                          for x in np.arange(-1, 2.01, .06) for y in np.arange(-1, 1.01, .06)], dtype='f4')
        # A surveyed switchback route deliberately goes away from the vertical
        # overlap before climbing, then returns on the upper floor.
        path = np.array([[0., 0., .4], [.2, 0., .4], [.4, 0., .4], [.6, 0., .4], [.8, 0., .4], [1., 0., .4],
                         [1.2, 0., .58], [1.4, 0., .76], [1.6, 0., .94], [1.8, 0., 1.12], [2., 0., 1.3],
                         [2.2, 0., 1.48], [2.4, 0., 1.66], [2.6, 0., 1.84], [2.8, 0., 2.02], [3., 0., 2.2],
                         [3.2, 0., 2.38], [3.4, 0., 2.56], [3.6, 0., 2.74], [3.8, 0., 2.92], [4., 0., 3.1],
                         [4.2, 0., 3.28], [4.4, 0., 3.4], [4.2, .2, 3.4], [4., .4, 3.4], [3.8, .4, 3.4],
                         [3.6, .4, 3.4], [3.4, .4, 3.4], [3.2, .4, 3.4], [3., .4, 3.4], [2.8, .4, 3.4],
                         [2.6, .4, 3.4], [2.4, .4, 3.4], [2.2, .4, 3.4], [2., .4, 3.4], [1.8, .4, 3.4],
                         [1.6, .4, 3.4], [1.4, .4, 3.4], [1.2, .4, 3.4], [1., .4, 3.4], [.8, .4, 3.4],
                         [.6, .4, 3.4], [.4, .4, 3.4], [.2, .4, 3.4], [0., .4, 3.4]])
        floors = [{'id':'floor_1','label':'一楼','z':0.,'body_z':.4,'body_height':.4},
                  {'id':'floor_2','label':'二楼','z':3.,'body_z':3.4,'body_height':.4}]
        # Test routing independently of surface extraction: known surveyed
        # body nodes with exact source-order edges, plus overlapping goals.
        edges = np.array([(i, i+1) for i in range(len(path)-1) if connect or i != 15], np.int32)
        node_floor = np.array([0 if p[2] < .41 else (1 if p[2] > 3.39 else -1) for p in path], np.int16)
        destination = self.root / ('connected' if connect else 'disconnected')
        q = np.tile([0., 0., 0., 1.], (len(path), 1))
        write_map(destination, cloud, path, q, floors, path, edges, node_floor, {'name':destination.name})
        return PatrolMap(destination)

    def test_same_xy_goals_keep_distinct_floor_heights_and_stairs_route(self):
        map_ = self.make_stacked_map()
        first = map_.snap_goal('floor_1', 0., 0.)
        upper = map_.snap_goal('floor_2', 0., .4)
        self.assertAlmostEqual(upper[2] - first[2], 3.)
        route = map_.plan(first, [upper])
        self.assertGreater(route[:, 0].max(), 4.)
        self.assertLessEqual(np.linalg.norm(np.diff(route, axis=0), axis=1).max(), .200001)
        self.assertGreater(np.unique(np.round(route[:, 2], 2)).size, 15)
        self.assertEqual(map_.floor_grid('floor_1')['data'].dtype, np.int8)
        self.assertLess(map_.floor_cloud('floor_1')[:, 2].max(), 1.5)

    def test_unknown_goal_and_disconnected_floor_fail_without_vertical_shortcut(self):
        map_ = self.make_stacked_map(connect=False)
        with self.assertRaisesRegex(ValueError, 'outside'):
            map_.snap_goal('floor_1', 100., 100.)
        with self.assertRaisesRegex(ValueError, 'connected'):
            map_.plan([0, 0, .4], [[0, .4, 3.4]])

    def test_rejected_click_reports_selected_floor_and_nearest_supported_location(self):
        map_ = self.make_stacked_map()
        with self.assertRaisesRegex(ValueError, 'outside') as caught:
            map_.snap_goal('floor_2', 100., 200.)
        self.assertIn('二楼', str(caught.exception))
        self.assertIn('最近可选位置', str(caught.exception))
        self.assertIn('(100.00, 200.00)', str(caught.exception))

    def test_new_map_half_metre_click_tolerance_still_snaps_to_same_floor_valid_node(self):
        old = self.make_stacked_map()
        with self.assertRaisesRegex(ValueError, 'outside'):
            old.snap_goal('floor_1', 0., -.45)
        path = old.directory / 'metadata.json'
        metadata = json.loads(path.read_text())
        metadata['max_goal_snap_m'] = .50
        path.write_text(json.dumps(metadata))
        updated = PatrolMap(old.directory)
        goal = updated.snap_goal('floor_1', 0., -.45)
        np.testing.assert_equal(goal, [0., 0., .4])
        self.assertTrue(any(np.array_equal(goal, p) for p in updated.nodes[updated.node_floor == 0]))
        with self.assertRaisesRegex(ValueError, 'outside'):
            updated.snap_goal('floor_1', 0., -.51)
        metadata['max_goal_snap_m'] = .501
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'snap limit'):
            PatrolMap(old.directory)

    def lower_tread_decoy(self, include_upper=True):
        lower = np.array([[x,y,-.593,1.] for x in np.arange(-2,2,.08) for y in np.arange(-1,1,.08)])
        upper = np.array([[x,y,3.20,1.] for x in np.arange(5,9,.08) for y in np.arange(-1,1,.08)])
        # Dense lower tread is in the SAME XY neighbourhood, so merely cropping
        # around upper-floor poses cannot fix the original global-mode error.
        decoy = np.array([[x,y,2.933,1.] for x in np.arange(5,9,.025) for y in np.arange(-1,1,.025)])
        cloud = np.vstack([lower, decoy, upper] if include_upper else [lower, decoy])
        trace = np.vstack([[[x,0,-.299] for x in np.linspace(-1,1,40)],
                           [[x,0,3.460] for x in np.linspace(6,8,40)]])
        first = {'id':'floor_1','label':'一楼','z':-.593,'body_z':-.299,'body_height':.294}
        second = {'id':'floor_2','label':'二楼','z':2.933,'body_z':3.460,'body_height':.527}
        return SimpleNamespace(cloud=cloud, trajectory=trace, floors=[first, second], node_floor=np.zeros(30, int))

    def test_repair_rejects_dense_nearby_lower_tread_and_preserves_first_floor_exactly(self):
        saved = self.lower_tread_decoy()
        before = json.dumps(saved.floors, sort_keys=True)
        repaired = repair_floor_levels(saved)
        self.assertEqual(repaired[0], saved.floors[0])
        self.assertAlmostEqual(repaired[1]['z'], 3.20)
        self.assertAlmostEqual(repaired[1]['body_height'], .26)
        self.assertGreater(repaired[1]['ground_selection']['validated_floor_cells'], 20)
        self.assertEqual(json.dumps(saved.floors, sort_keys=True), before)
        detected = detect_floors(saved.cloud, saved.trajectory)
        self.assertAlmostEqual(detected[1]['z'], 3.20)

    def test_repair_refuses_to_invent_support_when_only_lower_tread_was_measured(self):
        saved = self.lower_tread_decoy(include_upper=False)
        with self.assertRaisesRegex(ValueError, '没有'):
            repair_floor_levels(saved)

    def blind_start_map(self, wall=False):
        start = np.array([-.209, -.04, -.2])
        nodes = np.array([[.442,-.036,-.207],[.576,-.025,-.218],[.73,-.02,-.245],
                          [.90,0,-.27],[1.08,0,-.299],[1.24,0,-.299]])
        floor = {'id':'floor_1','label':'一楼','z':-.593,'body_z':-.299,'body_height':.294}
        cloud = np.array([[x,y,-.593,1.] for x in np.arange(.6,2,.06) for y in np.arange(-.8,.8,.06)])
        if wall:
            barrier = np.array([[.10,y,z,2.] for y in np.arange(-.6,.6,.03) for z in np.arange(-.4,.1,.03)])
            cloud = np.vstack([cloud,barrier])
        # Large stationary prefix must not consume the 2m travelled-distance
        # budget: these are source mm-level pose fluctuations, not walking.
        jitter = np.tile(start, (3000,1))
        jitter[:,1] += np.sin(np.arange(len(jitter)))*.001
        move = start + np.linspace(0.,1.,80)[:,None]*(nodes[0]-start)
        trajectory = np.vstack([jitter,move,nodes[1:]])
        q = np.tile([0.,0.,0.,1.],(len(trajectory),1))
        edges = np.array([(i,i+1) for i in range(len(nodes)-1)],dtype=np.int32)
        node_floor = np.array([-1,-1,-1,-1,0,0],dtype=np.int16)
        destination = self.root / ('start_wall' if wall else 'blind_start')
        write_map(destination,cloud,trajectory,q,[floor],nodes,edges,node_floor,
                  {'name':destination.name,'footprint_radius_m':.22,'obstacle_inflation_m':.02})
        return PatrolMap(destination),start

    def test_actual_651mm_start_gap_uses_ordered_surveyed_prefix_not_green_radius(self):
        map_,start = self.blind_start_map()
        self.assertAlmostEqual(map_._tree.query(start)[0], .65105, places=4)
        report = map_.start_attachment_report()
        self.assertTrue(report['attached'],report)
        path = map_.plan(start,[map_.nodes[-1]])
        np.testing.assert_allclose(path[0],start)
        np.testing.assert_allclose(path[-1],map_.nodes[-1])
        self.assertGreater(len(path[path[:,0] < .442]), 8)
        self.assertGreater(np.ptp(path[:,2]), .09)
        self.assertLessEqual(np.linalg.norm(np.diff(path,axis=0),axis=1).max(),.200001)
        # Ground-view free nodes are unchanged; unknown cells were not filled.
        self.assertEqual(np.count_nonzero(map_.node_floor==0),2)

    def test_survey_prefix_does_not_bypass_wall_or_off_trace_unknown_start(self):
        blocked,start = self.blind_start_map(wall=True)
        self.assertFalse(blocked.start_attachment_report()['attached'])
        with self.assertRaisesRegex(ValueError,'障碍'):
            blocked.plan(start,[blocked.nodes[-1]])
        valid,start = self.blind_start_map()
        with self.assertRaisesRegex(ValueError,'未知'):
            valid.plan(start+[0.,.30,0.],[valid.nodes[-1]])

    def test_collision_margin_is_separate_and_legacy_map_identity_still_loads(self):
        map_,_ = self.blind_start_map()
        self.assertEqual(map_.footprint_radius_m,.22)
        self.assertEqual(map_.obstacle_inflation_m,.02)
        data = json.loads((map_.directory/'metadata.json').read_text())
        original_id=data['map_id']
        arrays=[map_.cloud,map_.trajectory,map_.trajectory_quaternions,map_.nodes,map_.edges,map_.node_floor]
        self.assertNotEqual(original_id,map_digest(arrays,map_.floors,
            {'footprint_radius_m':.22,'obstacle_inflation_m':0.}))
        data.pop('identity_version')
        data.pop('obstacle_inflation_m')
        data['map_id']=map_digest(arrays,map_.floors)
        (map_.directory/'metadata.json').write_text(json.dumps(data))
        legacy=PatrolMap(map_.directory)
        self.assertEqual(legacy.obstacle_inflation_m,0.)
        self.assertEqual(legacy.footprint_radius_m,.22)

    def test_changed_archive_cannot_reuse_map_identity(self):
        map_ = self.make_stacked_map()
        path = map_.directory / 'metadata.json'
        data = json.loads(path.read_text())
        data['floors'][1]['z'] += .2
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'integrity'):
            PatrolMap(map_.directory)

    def test_off_graph_start_does_not_connect_through_thin_wall(self):
        map_ = self.make_stacked_map()
        # Place a thin vertical barrier across an otherwise short connector.
        wall = np.array([[.10, y, z, 1] for y in np.linspace(-.5, .5, 20)
                         for z in np.linspace(.1, .8, 20)], dtype='f4')
        map_._cloud_tree = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(np.vstack([map_.cloud[:, :3], wall[:, :3]]))
        with self.assertRaisesRegex(ValueError, 'obstacle'):
            map_._nearest(np.array([.09, 0., .4]))

    def test_detected_end_floors_exclude_intermediate_landing(self):
        trajectory = np.vstack([np.column_stack((np.linspace(0, 3, 60), np.zeros(60), np.full(60, z)))
                                for z in (.4, 1.9, 3.4)])
        cloud = np.array([[x, y, z, 5.] for z in (0., 1.5, 3.)
                          for x in np.arange(-1, 4, .1) for y in np.arange(-1, 1, .1)])
        floors = detect_floors(cloud, trajectory)
        self.assertEqual(len(floors), 2)
        np.testing.assert_allclose([f['z'] for f in floors], [0., 3.])

    def test_floor_graph_rejects_unobserved_gap_and_body_obstacle(self):
        cloud = np.array([[x, y, 0., 1.] for x in np.arange(-1, 3, .05)
                          for y in np.arange(-1, 1, .05) if not .9 < x < 1.3])
        obstacle = np.array([[.4, y, z, 2.] for y in np.arange(-.4, .41, .05) for z in (.2,.4,.6)])
        cloud = np.vstack([cloud, obstacle])
        trajectory = np.array([[-.5, 0, .4], [-.3, 0, .4], [-.1, 0, .4]])
        floors = [{'id':'floor_1','label':'一楼','z':0.,'body_z':.4,'body_height':.4}]
        nodes, edges, node_floor = build_graph(cloud, trajectory, floors)
        horizontal = nodes[node_floor == 0]
        self.assertFalse(np.any((horizontal[:, 0] > .85) & (horizontal[:, 0] < 1.35)))
        self.assertFalse(np.any((np.abs(horizontal[:, 0]-.4) < .20) & (np.abs(horizontal[:, 1]) < .35)))

    def test_full_surface_builder_connects_measured_stairs_between_two_storeys(self):
        lower = np.array([[x,y,0.,1.] for x in np.arange(-2,1.05,.05) for y in np.arange(-1,1.05,.05)])
        upper = np.array([[x,y,3.,1.] for x in np.arange(5.2,8.25,.05) for y in np.arange(-1,1.05,.05)])
        stairs = np.array([[x,y,step*.18,1.] for step in range(1,18)
                           for x in np.arange(1+(step-1)*.25,1+step*.25,.05) for y in np.arange(-.5,.55,.05)])
        cloud = np.vstack([lower, upper, stairs])
        trajectory = np.vstack([[[x,0,.4] for x in np.arange(-1,1,.12)],
                                [[1+(i+.5)*.25,0,.4+(i+1)*.18] for i in range(17)],
                                [[x,0,3.46] for x in np.arange(5.4,7,.12)]])
        floors = detect_floors(cloud, trajectory)
        nodes, edges, node_floor = build_graph(cloud, trajectory, floors)
        q = np.tile([0.,0.,0.,1.], (len(trajectory),1))
        destination = self.root / 'surface_fixture'
        write_map(destination, cloud, trajectory, q, floors, nodes, edges, node_floor, {'name':'surface_fixture'})
        map_ = PatrolMap(destination)
        route = map_.plan(map_.snap_goal('floor_1', -.8, 0), [map_.snap_goal('floor_2', 6.8, 0)])
        self.assertGreater(np.ptp(route[:, 2]), 3.)
        self.assertGreater(len(route), 30)
        self.assertLessEqual(np.linalg.norm(np.diff(route, axis=0), axis=1).max(), .200001)


if __name__ == '__main__':
    unittest.main()
