"""Forward stair preparation: slip pockets, genuine turns and recorded-data integrity."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.stair_slips import prepare_forward_stairs
from louti_bringup.survey_replay import SurveyReplay
from louti_bringup.taught_optimization import arc_length, resample, optimize_stair_route
from louti_bringup.survey_follower import SurveyFollower, ObstacleCloud
from louti_bringup.taught_route import TeachingRoute, load_replay_route
from louti_bringup.patrol_mission import prepare_saved_replay
from test_taught_route import archive


SLIP = [[0,0,.3],[.4,0,.55],[.8,0,.8],[1.,0,1.],
        [.96,0,1.15],[.75,0,.86],[1.10,0,1.1],[1.4,0,1.3],[1.7,0,1.5]]


def replay(points):
    p = resample(np.asarray(points, dtype=float))
    return SurveyReplay(p, .4, np.arange(len(p)), float(arc_length(p)[-1]), len(p), .02)


def follower_at(replay, position):
    f = SurveyFollower(replay.points, max_speed=.3, corridor=.4, collision_check_enabled=False)
    f.progress = float(f.arc[np.argmin(np.linalg.norm(f.points-position, axis=1))])
    f.started = True
    return f


class StairSlipTests(unittest.TestCase):
    def test_vertical_slip_missed_by_saved_optimizer_gets_forward_execution_copy(self):
        source = replay(SLIP)
        cached, old_report = optimize_stair_route(source)
        self.assertEqual(old_report['local_pockets_removed'], 0)
        original = cached.points.copy()
        fixed = prepare_forward_stairs(cached)
        self.assertEqual(len(fixed.stair_slip_repairs), 1)
        self.assertTrue(np.all(np.diff(fixed.points[:,0]) >= -1e-10))
        self.assertLess(fixed.length_m, cached.length_m-.5)
        np.testing.assert_array_equal(cached.points, original)
        np.testing.assert_array_equal(fixed.points[[0,-1]], original[[0,-1]])
        self.assertEqual(fixed.final_yaw, cached.final_yaw)
        # Every sample outside the reported edit remains exactly where it was.
        edit = fixed.stair_slip_repairs[0]; a = arc_length(original)
        unchanged = original[(a < edit['start_arc_m']) | (a > edit['end_arc_m'])]
        for point in unchanged:
            self.assertTrue(np.any(np.all(fixed.points == point, axis=1)))

    def test_old_field_sample_no_longer_targets_behind_the_robot(self):
        data = json.loads((ROOT/'tests/fixtures/stair_midflight_backtrack_20261210.json').read_text())
        source = replay(data['points']); fixed = prepare_forward_stairs(source)
        self.assertEqual(len(fixed.stair_slip_repairs), 1)
        sample = data['sample']; pose = np.asarray(sample['position'])
        old = SurveyFollower(source.points, max_speed=.3, corridor=.4, collision_check_enabled=False)
        old.progress = sample['progress_m']-data['start_arc_m']; old.started = True
        cloud = ObstacleCloud([pose], pose)
        old_result = old.tick(1., pose, sample['yaw_rad'], cloud, enabled=True)
        self.assertEqual(old_result.command[0], 0.)
        self.assertGreater(abs(old.diagnostics['heading_error_rad']), 2.5)
        f = follower_at(fixed, pose)
        result = f.tick(1., pose, sample['yaw_rad'], cloud, enabled=True)
        self.assertTrue(result.ready, result.reason)
        self.assertGreater(result.command[0], 0.)
        self.assertLess(abs(f.diagnostics['heading_error_rad']), .6)
        self.assertGreater(f.diagnostics['target_distance_xy_m'], .15)

    def test_motion_through_repaired_rising_segment_and_new_live_slip(self):
        fixed = prepare_forward_stairs(replay(SLIP))
        f = follower_at(fixed, np.array([.8,0,.8]))
        pose = np.array([.8,0,.8]); yaw = 0.
        slipped = False
        previous_progress = f.progress
        for step in range(160):
            result = f.tick(1.+step*.05, pose, yaw, ObstacleCloud([pose],pose), enabled=True)
            self.assertTrue(result.ready, result.reason)
            self.assertGreater(result.command[0], 0.)
            self.assertLess(abs(f.diagnostics['heading_error_rad']), .1)
            self.assertGreaterEqual(f.progress, previous_progress)
            previous_progress = f.progress
            if step == 25:
                # Live backward/downward displacement must leave the target ahead.
                pose -= [.06,0,.04]
                slipped = True
            else:
                pose[0] += result.command[0]*.05
                pose[2] = np.interp(pose[0], fixed.points[:,0], fixed.points[:,2])
            if pose[0] > 1.45:
                break
        else:
            self.fail('Forward guidance did not pass the slip pocket')
        self.assertTrue(slipped)

    def test_flat_entry_descending_flight_platform_and_no_rejoin_are_unchanged(self):
        entry = json.loads((ROOT/'tests/fixtures/stair_entry_turn_20261210.json').read_text())['points']
        flat = np.array(SLIP,dtype=float); flat[:,2] = .3
        descending = np.array(SLIP,dtype=float); descending[:,2] *= -1
        platform = [[0,0,.3],[.4,0,.6],[.8,0,.9],[1,0,1],
                    [1,.4,1],[.8,.4,1],[.4,.4,1.3],[0,.4,1.6]]
        terminal_return = [[0,0,.3],[.4,0,.55],[.8,0,.8],[1,0,1],[.8,0,.8],[.6,0,.7]]
        riser = [[0,0,.3],[.4,0,.6],[.8,0,.9],[.75,0,1.1],[1.1,0,1.2],[1.4,0,1.4]]
        for points in (entry, flat, descending, platform, terminal_return, riser):
            with self.subTest(points=points):
                original = replay(points)
                self.assertIs(prepare_forward_stairs(original), original)

    def test_lateral_detour_deep_drop_and_different_flight_are_not_joined(self):
        cases = []
        lateral = np.array(SLIP,dtype=float); lateral[5,1] = .3; cases.append(lateral)
        deep = np.array(SLIP,dtype=float); deep[5,2] = .35; cases.append(deep)
        onward_turn = np.array(SLIP,dtype=float)
        onward_turn[7:] = [[1.1,.3,1.3],[.8,.3,1.5]]; cases.append(onward_turn)
        for points in cases:
            with self.subTest(points=points):
                original = replay(points)
                self.assertIs(prepare_forward_stairs(original), original)

    def test_repair_is_rigid_transform_equivariant(self):
        source = replay(SLIP)
        fixed = prepare_forward_stairs(source)
        theta = 2.1; c,s = math.cos(theta),math.sin(theta)
        rotation = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        offset = np.array([3.,-5.,2.])
        moved = replace(source,points=source.points@rotation.T+offset)
        actual = prepare_forward_stairs(moved)
        self.assertEqual(len(actual.stair_slip_repairs), 1)
        np.testing.assert_allclose(actual.points,fixed.points@rotation.T+offset,atol=1e-12)

    def test_saved_v4_cache_is_validated_before_readonly_execution_preparation(self):
        m = archive(); r = TeachingRoute(m)
        for i,p in enumerate(resample(np.asarray(SLIP,dtype=float))):
            r.append(p,[0.,0.,0.,1.],100.+i*.1,'s')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'stairs_v4.json'; r.save(path,optimize_stairs=True)
            original=path.read_bytes()
            baseline=load_replay_route(m,path)
            fixed=load_replay_route(m,path,forward_stairs=True)
            self.assertEqual(len(fixed.stair_slip_repairs),1)
            self.assertLess(fixed.length_m,baseline.length_m)
            self.assertEqual(path.read_bytes(),original)
            # Session file, display and follower all consume this same copy.
            points, goals=prepare_saved_replay(fixed,fixed.points[0],.4)
            np.testing.assert_array_equal(points,fixed.points)
            self.assertEqual(goals,[len(points)-1])
            data=json.loads(original); data['prepared_route']['points'][4][0] += .1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'不一致'):
                load_replay_route(m,path,forward_stairs=True)

    def test_unprepared_recording_and_original_mapping_survey_keep_previous_geometry(self):
        m = archive(); r = TeachingRoute(m)
        for i,p in enumerate(resample(np.asarray(SLIP,dtype=float))):
            r.append(p,[0.,0.,0.,1.],100.+i*.1,'s')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'legacy.json'; r.save(path)
            for source in (path, None):
                baseline=load_replay_route(m,source)
                actual=load_replay_route(m,source,forward_stairs=True)
                np.testing.assert_array_equal(actual.points,baseline.points)
                self.assertEqual(actual.stair_slip_repairs,())


if __name__ == '__main__':
    unittest.main()
