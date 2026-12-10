import importlib.util
from pathlib import Path
import unittest
import tempfile
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('patrol_display',ROOT/'visualization/patrol_display.py')
display=importlib.util.module_from_spec(spec);spec.loader.exec_module(display)


class TestMap:
    map_id='two-level-test'
    floors=[{'id':'floor_1','label':'一楼','z':-.6},{'id':'floor_2','label':'二楼','z':3.0}]
    body_height=.4
    cloud=np.array([[0,0,-.6,5],[0,0,3.,6],[.2,.3,3.2,7]],dtype=np.float32)
    def snap_goal(self,floor,x,y):
        if not (0<=x<=3 and 0<=y<=3):
            raise ValueError('Unsupported target')
        return np.array([x,y,next(f['z'] for f in self.floors if f['id']==floor)+self.body_height])
    def floor_cloud(self,floor):
        z=next(f['z'] for f in self.floors if f['id']==floor)
        return self.cloud[np.abs(self.cloud[:,2]-z)<.5]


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


if __name__=='__main__':unittest.main()
