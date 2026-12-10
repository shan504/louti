import importlib.util
import ast
import copy
import json
import time
from array import array
from pathlib import Path
import unittest
import tempfile
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('patrol_display',ROOT/'visualization/patrol_display.py')
display=importlib.util.module_from_spec(spec);spec.loader.exec_module(display)


class TestMap:
    map_id='two-level-test'
    floors=[{'id':'floor_1','label':'一楼','z':-.6},{'id':'floor_2','label':'二楼','z':3.0}]
    body_height=.4
    cloud=np.array([[0,0,-.6,5],[0,0,3.,6],[.2,.3,3.2,7]],dtype=np.float32)
    nodes=np.array([[0.,0.,-.2],[1.,2.,3.4],[.2,.3,3.4],[.5,.5,1.5]])
    node_floor=np.array([0,1,1,-1])
    metadata={'resolution': .15}
    def snap_goal(self,floor,x,y):
        if not (0<=x<=3 and 0<=y<=3):
            raise ValueError('Unsupported target')
        return np.array([x,y,next(f['z'] for f in self.floors if f['id']==floor)+self.body_height])
    def floor_cloud(self,floor):
        z=next(f['z'] for f in self.floors if f['id']==floor)
        return self.cloud[np.abs(self.cloud[:,2]-z)<.5]
    def floor_grid(self, floor):
        return {'origin': [0., 0.], 'resolution': .15, 'width': 2, 'height': 2,
                'data': np.zeros((2,2), dtype=np.int8)}


class FloorSelectionTests(unittest.TestCase):
    def setUp(self):
        self.map=TestMap();self.selection=display.FloorSelection(self.map,1000000000)

    def resolve(self,stamp=1100000000,now=1200000000):
        return self.selection.resolve(display.FLOOR_FRAME,[1,2,0],[0,0,0,1],stamp,now)

    def test_identical_xy_on_two_floors_retains_distinct_body_heights(self):
        lower=self.resolve()
        self.selection.select('floor_2',1200000000)
        upper=self.resolve(1300000000,1400000000)
        self.assertEqual(lower['floor_id'],'floor_1')
        self.assertEqual(upper['floor_id'],'floor_2')
        self.assertAlmostEqual(upper['position'][2]-lower['position'][2],3.6)
        self.assertEqual(upper['map_id'],self.map.map_id)
        self.assertEqual(upper['selected_generation'],2)

    def test_delayed_click_cannot_be_reinterpreted_on_new_floor(self):
        self.selection.select('floor_2',1200000000)
        with self.assertRaisesRegex(ValueError,'Floor changed'):
            self.resolve(1100000000,1300000000)
        with self.assertRaises(ValueError):
            self.resolve(1300000000,8000000000)
        with self.assertRaises(ValueError):
            self.resolve(8000000000,1300000000)

    def test_clock_uncertainty_never_crosses_floor_change_or_age_limit(self):
        self.selection.select('floor_2', 1_200_000_000)
        args = (display.FLOOR_FRAME, [1,2,0], [0,0,0,1])
        with self.assertRaisesRegex(ValueError, 'Floor changed'):
            self.selection.resolve(*args, 1_210_000_000, 1_300_000_000, 20_000_000)
        target = self.selection.resolve(*args, 1_250_000_000, 1_300_000_000, 20_000_000)
        self.assertEqual(target['floor_id'], 'floor_2')
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            self.selection.resolve(*args, 1_250_000_000, 6_240_000_000, 20_000_000)
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            self.selection.resolve(*args, 1_250_000_000, 1_160_000_000, 20_000_000)

    def test_invalid_goal_and_frame_never_become_queue_target(self):
        for frame,xyz,quat in [('map',[1,2,0],[0,0,0,1]),
                               (display.FLOOR_FRAME,[1,2,3.6],[0,0,0,1]),
                               (display.FLOOR_FRAME,[9,9,0],[0,0,0,1]),
                               (display.FLOOR_FRAME,[1,2,0],[0,0,0,0])]:
            with self.assertRaises(ValueError):
                self.selection.resolve(frame,xyz,quat,1100000000,1200000000)

    def test_cloud_floor_slice_is_local_display_copy_without_other_floor(self):
        original=self.map.cloud.copy()
        self.selection.select('floor_2',1200000000)
        points=self.selection.cloud()
        self.assertEqual(len(points),2)
        np.testing.assert_allclose(points[:,2],[0,.2],atol=1e-6)
        np.testing.assert_array_equal(self.map.cloud,original)
        self.selection.select('floor_1',1300000000)
        self.assertEqual(len(self.selection.cloud()),1)
        self.assertAlmostEqual(self.selection.cloud()[0,2],0)

    def test_same_floor_selection_keeps_click_generation_and_unknown_rejected(self):
        self.assertFalse(self.selection.select('floor_1',1500000000))
        self.assertEqual(self.selection.generation,1)
        with self.assertRaises(ValueError):
            self.selection.select('floor_99',1600000000)

    def test_real_prepared_map_contract_grid_and_goal_heights(self):
        sys.path.insert(0, str(ROOT/'src/louti_bringup'))
        from louti_bringup.patrol_map import PatrolMap, write_map
        with tempfile.TemporaryDirectory() as directory:
            nodes=np.array([[0,0,.4],[.2,0,.4],[0,0,3.4],[.2,0,3.4]],dtype=float)
            cloud=np.array([[x,y,z,1] for z in (0.,3.) for x in (-.2,0,.2) for y in (-.2,0,.2)],dtype='f4')
            floors=[{'id':'floor_1','label':'一楼','z':0.,'body_z':.4,'body_height':.4},
                    {'id':'floor_2','label':'二楼','z':3.,'body_z':3.4,'body_height':.4}]
            destination=Path(directory)/'saved'
            write_map(destination,cloud,nodes,np.tile([0,0,0,1],(4,1)),floors,nodes,
                      np.array([[0,1],[2,3]],dtype=np.int32),np.array([0,0,1,1],dtype=np.int16),{'name':'ui-contract'})
            map_=PatrolMap(destination)
            selection=display.FloorSelection(map_,1000000000)
            selection.select('floor_2',1100000000)
            goal=selection.resolve(display.FLOOR_FRAME,[.2,0,0],[0,0,0,1],1200000000,1300000000)
            self.assertEqual(goal['map_id'],map_.map_id)
            np.testing.assert_allclose(goal['position'],[.2,0,3.4])
            np.testing.assert_allclose(selection.cloud()[:,2],0.)
            grid=map_.floor_grid(selection.selected)
            self.assertEqual(grid['data'].shape,(grid['height'],grid['width']))
            self.assertEqual(grid['data'].dtype,np.int8)

    def test_display_bound_and_invalid_cloud(self):
        points=np.arange(400,dtype=np.float32).reshape(100,4)
        out=display.bounded_points(points,7)
        self.assertEqual(out.shape,(7,4))
        self.assertTrue({r.tobytes() for r in out}<={r.tobytes() for r in points})
        with self.assertRaises(ValueError):
            display.bounded_points(np.array([[1,2,np.nan,4]]))

    def test_walkable_overlay_is_exact_selected_graph_nodes_without_stair_nodes(self):
        original = self.map.nodes.copy()
        self.selection.select('floor_2', 1_100_000_000)
        _, _, cells, stats = self.selection.view()
        np.testing.assert_array_equal(cells[:,:2], self.map.nodes[self.map.node_floor == 1,:2])
        np.testing.assert_allclose(cells[:,2], .03)
        np.testing.assert_array_equal(self.map.nodes, original)
        self.assertEqual(stats['walkable_count'], 2)
        self.assertEqual(stats['xy_bounds'], [.2, 1., .3, 2.])
        self.assertIsNone(stats['error'])

    def test_empty_new_floor_returns_clear_layers_never_previous_floor(self):
        first = self.selection.view()
        self.assertTrue(len(first[0]))
        self.map.nodes = np.array([[0.,0.,-.2]])
        self.map.node_floor = np.array([0])
        self.selection.select('floor_2', 1_100_000_000)
        cloud, grid, cells, stats = self.selection.view()
        self.assertEqual(cloud.shape, (0,4))
        self.assertEqual(cells.shape, (0,3))
        np.testing.assert_array_equal(grid['data'], [[-1]])
        self.assertEqual(stats['floor_id'], 'floor_2')
        self.assertEqual(stats['walkable_count'], 0)
        self.assertIn('清空楼层视图', stats['error'])

    def test_grid_failure_clears_floor_layers_together(self):
        self.map.floor_grid = lambda _: (_ for _ in ()).throw(ValueError('Floor view exceeds display budget'))
        cloud, grid, cells, stats = self.selection.view()
        self.assertEqual(len(cloud), 0)
        self.assertEqual(len(cells), 0)
        np.testing.assert_array_equal(grid['data'], [[-1]])
        self.assertEqual(stats['error_detail'], 'Floor view exceeds display budget')


class OperatorSummaryTests(unittest.TestCase):
    def setUp(self):
        self.selection = display.FloorSelection(TestMap(), 1_000_000_000)
        self.ui = display.OperatorSummary(self.selection)

    def ready(self):
        self.ui.update('localization', {'valid': True, 'reason': '定位已就绪'}, 10.)
        self.ui.update('armed', False, 10.)
        self.ui.update('mission', {'phase': 'idle', 'goals': [], 'can_start': True}, 10.)

    def test_ready_is_live_and_never_lingers_after_status_silence(self):
        self.ready()
        state, _, _ = self.ui.texts(10.1)
        self.assertIn('可以点击', state)
        self.assertIn('地图匹配已通过', state)
        self.assertLessEqual(len(state.splitlines()), 4)
        stale, _, _ = self.ui.texts(12.)
        self.assertNotIn('可以点击', stale)
        self.assertNotIn('地图匹配已通过', stale)
        self.assertIn('超时', stale)

    def test_unknown_armed_state_does_not_say_motion_is_disabled(self):
        self.ui.update('mission', {'phase': 'idle', 'goals': [], 'can_start': True}, 10.)
        self.ui.update('localization', {'valid': True}, 10.)
        state, _, _ = self.ui.texts(10.1)
        self.assertNotIn('运动门控：未启用', state)
        self.assertNotIn('可以点击', state)

    def test_missing_browser_clock_calibration_is_actionable(self):
        self.ready()
        self.ui.update('clock', {'ready': False}, 10.)
        state, _, _ = self.ui.texts(10.1)
        self.assertIn('点击校准浏览器时间', state)
        self.assertIn('http://192.168.1.230:8767', state)
        self.assertNotIn('可以点击', state)

    def test_numbered_queue_reports_only_mission_confirmed_goals(self):
        self.ui.event('已提交目标，等待任务节点确认编号')
        _, queue, _ = self.ui.texts(10.)
        self.assertNotIn('已确认 1', queue)
        goal = {'floor_id': 'floor_2', 'position': [1., 2., 3.4], 'yaw': np.pi/2}
        self.ui.update('mission', {'phase': 'idle', 'goals': [goal],
            'last_command': {'seq': 1, 'command': 'goal', 'accepted': True, 'message': '已添加第 1 个目标'}}, 10.)
        _, queue, feedback = self.ui.texts(10.1)
        self.assertIn('已确认 1 个', queue)
        self.assertIn('1. 二楼', queue)
        self.assertIn('90°', queue)
        self.assertIn('已确认：已添加第 1 个目标', feedback)

    def test_repeated_status_does_not_overwrite_new_click_rejection(self):
        status = {'phase': 'idle', 'goals': [], 'last_command': {
            'seq': 2, 'accepted': False, 'message': '请先设置初始位姿'}}
        self.ui.update('mission', status, 10.)
        self.ui.event('楼层已切换，这次旧点击未添加')
        self.ui.update('mission', status, 10.2)
        _, _, feedback = self.ui.texts(10.3)
        self.assertIn('旧点击未添加', feedback)
        self.assertNotIn('请先设置初始位姿', feedback)

    def test_seed_rejection_is_visible_even_before_any_goal(self):
        self.ui.update('localization', {'valid': False, 'reason': '初始位姿未通过',
            'seed_received_count': 1, 'seed_status': 'rejected', 'seed_error': '请先等待实时定位有效'}, 10.)
        state, _, feedback = self.ui.texts(10.2)
        self.assertIn('初始位姿未通过', state)
        self.assertIn('请先等待实时定位有效', feedback)

    def test_wrong_window_rejection_has_actionable_chinese_message(self):
        message = display.operator_error_text('Click in the floor navigation panel with frame louti_selected_floor')
        self.assertIn('右侧', message)
        self.assertIn('发布点位', message)

    def test_replay_summary_has_no_floor_click_or_clock_calibration_instructions(self):
        self.ui = display.OperatorSummary(self.selection, replay=True)
        self.ready()
        state, queue, feedback = self.ui.texts(10.1)
        self.assertIn('轨迹回放', state)
        self.assertIn('保存轨迹连续执行', queue)
        self.assertNotIn('点选：', state)
        self.assertNotIn('点位置', queue)
        self.assertNotIn('楼层', feedback)

    def test_supervised_replay_policy_visible_without_new_layout(self):
        self.ui = display.OperatorSummary(self.selection, replay=True)
        self.ready()
        self.ui.update('mission', {'phase':'idle', 'can_start':True,
                                  'collision_check_enabled':False}, 10.)
        state, _, _ = self.ui.texts(10.1)
        self.assertIn('点云碰撞停车：关闭（人工监护）',state)
        self.assertIn('运动门控：未启用',state)
        self.assertNotIn('点云碰撞停车：关闭',self.ui.texts(12.)[0])

    def test_replay_node_skips_clock_server_live_cloud_and_floor_preparation(self):
        tree = ast.parse((ROOT/'visualization/patrol_display.py').read_text())
        cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'PatrolDisplay')
        class Node:
            def __init__(self, name):
                self.subscriptions, self.publications = [], []
            def get_clock(self):
                return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000,
                    to_msg=lambda: SimpleNamespace(sec=10,nanosec=0)))
            def create_publisher(self, kind, topic, *args, **kwargs):
                return SimpleNamespace(publish=lambda msg: self.publications.append((topic,msg)),
                                       get_subscription_count=lambda: 1)
            def create_subscription(self, kind, topic, callback, *args, **kwargs):
                self.subscriptions.append(topic)
            def create_timer(self, *_args):
                pass
        def forbidden(*args, **kwargs):
            self.fail('Replay display must not create a click clock, floor map or live cloud')
        def transform_message():
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0,nanosec=0)),
                transform=SimpleNamespace(translation=SimpleNamespace(),rotation=SimpleNamespace()))
        class PointField(SimpleNamespace):
            FLOAT32=7
        namespace = {'Node':Node,'options':SimpleNamespace(replay=True),'saved_map':TestMap(),
            'FloorSelection':display.FloorSelection,'OperatorSummary':display.OperatorSummary,
            'OperatorClock':forbidden,'MAP_FRAME':display.MAP_FRAME,'GROUND_FRAME':display.GROUND_FRAME,
            'FLOOR_FRAME':display.FLOOR_FRAME,'PREFIX':display.PREFIX,'bounded_points':display.bounded_points,
            'PointCloud2':lambda:SimpleNamespace(header=SimpleNamespace()),'PointField':PointField,
            'TransformStamped':transform_message,'TFMessage':lambda **kw:SimpleNamespace(**kw),
            'String':SimpleNamespace,'MarkerArray':object,'OccupancyGrid':object,
            'PoseWithCovarianceStamped':object,'PoseStamped':object,'Bool':object,'Odometry':object,
            'QoSProfile':lambda **kw:kw,'DurabilityPolicy':SimpleNamespace(TRANSIENT_LOCAL=1),
            'ReliabilityPolicy':SimpleNamespace(BEST_EFFORT=1),'qos_profile_sensor_data':object(),
            'np':np,'array':array,'json':json,'time':time,'copy':copy}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'<patrol-display>', 'exec'),namespace)
        node_type=namespace['PatrolDisplay']
        node_type.refresh_floor=forbidden
        node_type.draw_live=forbidden
        node=node_type()
        node.tick()
        self.assertIsNone(node.operator_clock)
        self.assertNotIn('/louti/lio/cloud_registered',node.subscriptions)
        self.assertNotIn('/louti/patrol/goal',node.subscriptions)
        self.assertNotIn('/louti/patrol/initialpose',node.subscriptions)
        self.assertNotIn('/louti/patrol/floor',node.subscriptions)
        published=[topic for topic,_ in node.publications]
        self.assertIn('/louti/patrol/map_cloud',published)
        self.assertIn('/louti/patrol/tf',published)
        self.assertNotIn('/louti/patrol/floor_cloud',published)
        self.assertNotIn('/louti/patrol/floor_live_cloud',published)

    def test_outside_walkable_rejection_keeps_measured_nearest_cell_details(self):
        detail = '二楼：点击 (1.2,3.4)；最近可选位置 (0.2,0.3)，距离 3.26 米，超过 0.35 米范围。'
        message = display.operator_error_text('Target is outside observed, footprint-supported free floor; choose a visible free cell\n' + detail)
        self.assertIn('请点浅色可通行区域', message)
        self.assertIn(detail, message)
        self.assertNotIn('Target is outside', message)

    def test_queue_explains_actual_floor_cell_count_bounds_and_empty_floor(self):
        self.ui.update('mission', {'phase': 'idle', 'goals': []}, 10.)
        self.ui.update('floor_view', {'walkable_count': 2, 'xy_bounds': [.2,1.,.3,2.], 'error': None}, 10.)
        _, queue, _ = self.ui.texts(10.2)
        self.assertIn('一楼可通行地面单元：2 个', queue)
        self.assertIn('X 0.20～1.00', queue)
        self.assertIn('灰色点云仅供观察', queue)
        self.selection.select('floor_2', 1_200_000_000)
        self.ui.update('floor_view', {'walkable_count': 0, 'xy_bounds': None, 'error': '这一层没有可选地面'}, 10.3)
        _, queue, _ = self.ui.texts(10.4)
        self.assertIn('二楼可通行地面单元：0 个', queue)
        self.assertIn('这一层没有可选地面', queue)
        self.assertNotIn('X 0.20～1.00', queue)


if __name__=='__main__':unittest.main()
