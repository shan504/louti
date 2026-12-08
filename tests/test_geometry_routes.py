import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/louti_bringup'))
from louti_bringup.geometry import transform, body_pose, matrix_quaternion, quaternion_matrix, nearest_distance
from louti_bringup.routes import load_route, save_route, at_route_start


class GeometryTests(unittest.TestCase):
    def test_tilted_mount_is_removed_exactly_once(self):
        # body->world orientation differs from the tilted IMU. Construct known
        # truth, synthesize IMU observation, and recover body (including lever arm).
        wb=transform([2.,-1.,3.],[0.,0.,math.sin(.4),math.cos(.4)])
        bl=transform([.2,0.,.1],[0.,math.sin(.3),0.,math.cos(.3)])
        il=transform([-.011,-.02329,.04412],[0.,0.,0.,1.])
        wi=wb@bl@np.linalg.inv(il)
        np.testing.assert_allclose(body_pose(wi,bl,il),wb,atol=1e-12)
    def test_quaternion_round_trip_near_pi(self):
        for angle in [0.,.7,math.pi-1e-9,math.pi]:
            r=quaternion_matrix([math.sin(angle/2),0.,0.,math.cos(angle/2)])
            np.testing.assert_allclose(quaternion_matrix(matrix_quaternion(r)),r,atol=1e-12)
    def test_invalid_quaternion_is_rejected(self):
        with self.assertRaises(ValueError): quaternion_matrix([0.,0.,0.,0.])
    def test_corridor_is_3d_not_flattened_across_floors(self):
        self.assertGreater(nearest_distance([.5,0.,3.],[[0.,0.,0.],[1.,0.,0.]]),2.9)
    def test_route_start_requires_forward_alignment(self):
        points=[[0.,0.,.4],[.4,0.,.6]]
        self.assertTrue(at_route_start([0.,0.,.4],0.,points,.3))
        self.assertFalse(at_route_start([0.,0.,.4],math.pi,points,.3))
        self.assertFalse(at_route_start([0.,0.,3.4],0.,points,.3))
    def test_route_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'route.yaml'
            save_route(p,'session-a',[[0,0,.4],[.4,0,.6],[.8,0,.8]])
            self.assertEqual(load_route(p)['session_id'],'session-a')
            with self.assertRaises(FileExistsError): save_route(p,'session-b',[[0,0,0],[1,0,0]])
    def test_route_rejects_gap_nan_and_wrong_frame(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'route.yaml'
            for points,frame in [([[0,0,0],[2,0,0]],'louti_world'),([[0,0,0],[float('nan'),0,0]],'louti_world'),([[0,0,0],[1,0,0]],'map')]:
                p.write_text(yaml.safe_dump(dict(schema=1,session_id='a',frame=frame,body_waypoints=points)))
                with self.assertRaises(ValueError): load_route(p)


if __name__=='__main__': unittest.main()
