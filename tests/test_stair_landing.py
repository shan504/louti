"""Synthetic stair guidance regressions, not a field or foot-contact simulation."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/louti_bringup'))
from louti_bringup.survey_follower import SurveyFollower, ObstacleCloud
from louti_bringup.taught_optimization import resample


def follower(points):
    return SurveyFollower(resample(np.asarray(points, dtype=float)), max_speed=.3,
                          corridor=.4, collision_check_enabled=False)


ROUTE = [[0,0,.4],[1,0,1.4],[2,0,2.4],[2.5,0,2.4],
         [2.5,1,2.4],[2,1,2.4],[1,1,3.4],[0,1,4.4],
         [-.5,1,4.4],[-.5,2,4.4],[0,2,4.4],[1,2,5.4],
         [2,2,6.4],[2.5,2,6.4],[3,2,6.4]]


def tick(f, pose, yaw=0., now=1., enabled=True):
    pose = np.asarray(pose, dtype=float)
    return f.tick(now,pose,yaw,ObstacleCloud([pose],pose),enabled=enabled)


class LandingTests(unittest.TestCase):
    def test_three_flights_detected_in_order_with_distinct_landings(self):
        f=follower(ROUTE)
        self.assertEqual(len(f.stair_guide.sections),3)
        for flight,z in zip(f.stair_guide.sections,(2.4,4.4,6.4)):
            self.assertAlmostEqual(flight['gate_position'][2],z,delta=.035)
            self.assertGreater(flight['gate_arc_m'],flight['landing_arc_m'])

    def test_height_offset_does_not_turn_toward_centimetre_carrot(self):
        f=follower(ROUTE); f.started=True; f.progress=.725*math.sqrt(2)
        r=tick(f,[.9,.05,.95]) # Below reference by .35m, still inside 3D corridor.
        self.assertTrue(r.ready,r.reason)
        self.assertGreater(r.command[0],0.)
        self.assertLess(abs(f.diagnostics['heading_error_rad']),.18)
        self.assertGreater(f.diagnostics['target_distance_xy_m'],.24)
        self.assertEqual(f.diagnostics['stair_phase'],'approach_landing')

    def test_landing_turn_waits_for_live_height_and_then_releases(self):
        f=follower(ROUTE); flight=f.stair_guide.sections[1]
        gate=np.asarray(flight['gate_position']); heading=math.pi
        f.started=True; f.progress=flight['gate_arc_m']-.03
        low=gate-[0,0,.18]
        r=tick(f,low,heading)
        self.assertTrue(r.ready,r.reason)
        self.assertEqual(r.command,(0.,0.,0.))
        for i in range(1,20):
            r=tick(f,low,heading,1.+.05*i)
            self.assertEqual(f.stair_guide.active,1)
            self.assertLessEqual(f.progress,flight['gate_arc_m'])
        r=tick(f,gate,heading,2.)
        self.assertTrue(r.ready,r.reason)
        self.assertIn(1,f.stair_guide.released)
        self.assertEqual(f.diagnostics['stair_phase'],'ordinary')
        # Actual platform corner remains available after the gate.
        f.progress=flight['gate_arc_m']+.25
        pose=f.point(f.progress)
        r=tick(f,pose,heading,2.05)
        self.assertTrue(r.ready,r.reason)
        self.assertGreater(abs(r.command[2]),.1)

    def test_live_slip_keeps_ordered_forward_guidance(self):
        f=follower(ROUTE); f.started=True; f.progress=1.3
        before=f.progress
        for i,pose in enumerate(([1.,0,1.4],[.94,0,1.34],[.96,0,1.36])):
            r=tick(f,pose,now=1.+i*.05)
            self.assertTrue(r.ready,r.reason)
            self.assertGreater(r.command[0],0.)
            self.assertLess(abs(r.command[2]),.01)
            self.assertGreaterEqual(f.progress,before)
            before=f.progress

    def test_no_platform_descending_and_flat_hairpin_not_classified(self):
        for p in ([[0,0,.4],[1,0,1.4],[2,0,2.4]],
                  [[0,0,2.4],[1,0,1.4],[2,0,.4],[3,0,.4]],
                  [[0,0,.4],[1,0,.4],[1,.5,.4],[0,.5,.4]],
                  [[0,0,.4],[1,0,1.4],[1,.5,1.4],[0,.5,2.4]]):
            self.assertEqual(follower(p).stair_guide.sections,[])

    def test_preflight_does_not_release_gate_or_advance(self):
        f=follower(ROUTE)
        r=tick(f,f.point(0.),enabled=False)
        self.assertEqual(r.command,(0.,0.,0.))
        self.assertEqual(f.progress,0.)
        self.assertIsNone(f.stair_guide.active)
        self.assertEqual(f.stair_guide.released,set())

    def test_rotation_translation_and_route_integrity(self):
        original=resample(np.asarray(ROUTE,float)); theta=1.3
        R=np.array([[math.cos(theta),-math.sin(theta),0],
                    [math.sin(theta),math.cos(theta),0],[0,0,1]])
        a=follower(ROUTE); b=follower(np.asarray(ROUTE)@R.T+[8,3,-2])
        self.assertEqual(len(a.stair_guide.sections),len(b.stair_guide.sections))
        np.testing.assert_array_equal(a.points,original)
        for x,y in zip(a.stair_guide.sections,b.stair_guide.sections):
            np.testing.assert_allclose(np.asarray(x['gate_position'])@R.T+[8,3,-2],y['gate_position'],atol=1e-10)

    def test_sampled_three_flight_ascent_releases_each_platform_in_order(self):
        f=follower(ROUTE)
        seen=[]
        for i,a in enumerate(np.r_[np.arange(0.,f.total,.025),f.total]):
            pose=f.point(a)
            tangent=f.point(min(f.total,a+.02))-f.point(max(0.,a-.02))
            yaw=math.atan2(tangent[1],tangent[0])
            r=tick(f,pose,yaw,1.+i*.1)
            self.assertTrue(r.ready,r.reason)
            if f.stair_guide.active is not None and f.stair_guide.active not in seen:
                seen.append(f.stair_guide.active)
        self.assertEqual(seen,[0,1,2])
        self.assertEqual(f.stair_guide.released,{0,1,2})
        self.assertTrue(r.completed)

    def test_invalid_localization_still_stops(self):
        f=follower(ROUTE)
        r=f.tick(1.,np.asarray(ROUTE[0]),0.,ObstacleCloud([ROUTE[0]],ROUTE[0]),enabled=True,healthy=False)
        self.assertFalse(r.ready)
        self.assertEqual(r.command,(0.,0.,0.))
