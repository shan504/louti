"""New manual routes reuse the map without replacing its survey or commands."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/louti_bringup'))
from louti_bringup.taught_route import (TeachingRoute, TeachingCapture, TeachingJournal,
    load_replay_route, recording_blocker)
from louti_bringup.patrol_mission import prepare_saved_replay


def archive():
    p = np.column_stack((np.linspace(0, 2, 21), np.zeros(21), np.full(21, .3)))
    return SimpleNamespace(map_id='test-map-identity', trajectory=p,
        trajectory_quaternions=np.tile([0.,0.,0.,1.], (len(p),1)),
        metadata={'start_body_pose': {'position': [0.,0.,.3], 'orientation': [0.,0.,0.,1.]}})


def record(m):
    r = TeachingRoute(m)
    # A new turn and a climb distinct from the original straight survey.
    for i in range(21):
        r.append([0., i*.05, .3+max(0, i-10)*.05], [0.,0.,0.,1.], 100.+i*.1, 'session-a')
    return r


def state_at(t, position, valid=True, shift=0.):
    body = np.eye(4); body[:3,3] = position
    alignment = np.eye(4); alignment[0,3] = shift
    return dict(session='s', body=body, body_rx=t, body_stamp=100.+t,
        live=True, live_rx=t, armed=False, armed_rx=t, status_rx=t,
        status={'valid':valid, 'map_id':'test-map-identity', 'session_id':'s',
                'calibration_verified':True, 'reason':'Confirming localization: 1/3 scans'},
        alignment=alignment, alignment_rx=t)


def capture_at_start(journal=None):
    capture = TeachingCapture(TeachingRoute(archive(), journal=journal))
    capture.step(state_at(0., [0.,0.,.3]), 0., 100.)
    capture.step(state_at(1., [0.,0.,.3]), 1., 101.)
    return capture


class TaughtRouteTests(unittest.TestCase):
    def test_three_scan_reconfirmation_buffers_actual_stair_poses_then_saves(self):
        c = capture_at_start()
        stamps = [101.]
        for i in range(1, 17):
            t = 1.+i*.1
            p = [i*.025, 0., .3+i*.015]
            label = c.step(state_at(t, p, valid=False), t, 100.+t)
            stamps.append(100.+t)
            self.assertIn('暂存', label)
        self.assertEqual(len(c.recorder.positions), 1)
        self.assertEqual(len(c.pending), 16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            with self.assertRaisesRegex(ValueError, '等待地图确认'):
                c.save(path)
            self.assertFalse(path.exists())
            t = 2.7
            c.step(state_at(t, [.425,0.,.555], shift=.02), t, 100.+t)
            stamps.append(100.+t)
            self.assertEqual(c.recovered_frames, 16)
            np.testing.assert_allclose(c.recorder.stamps, stamps)
            # All rising LIO samples survive, transformed only after verification.
            for i, position in enumerate(c.recorder.positions[1:], 1):
                np.testing.assert_allclose(position, [i*.025+.02, 0., .3+i*.015])
            c.save(path)
            loaded = load_replay_route(c.recorder.map, path)
            np.testing.assert_allclose(loaded.points[-1], [.445,0.,.555])

    def test_recovery_with_large_map_shift_or_rotation_cannot_join_buffer(self):
        for kind in ('translation', 'rotation'):
            c = capture_at_start()
            c.step(state_at(1.1, [.02,0.,.3], valid=False), 1.1, 101.1)
            restored = state_at(1.2, [.04,0.,.3], shift=.3 if kind=='translation' else 0.)
            if kind == 'rotation':
                theta = np.radians(6.)
                restored['alignment'][:2,:2] = [[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, '修正'):
                c.step(restored, 1.2, 101.2)
            self.assertEqual(len(c.recorder.positions), 1)

    def test_map_reconfirmation_deadline_is_bounded(self):
        c = capture_at_start()
        for i in range(1, 41):
            t = 1.+i*.1
            c.step(state_at(t, [i*.005,0.,.3], valid=False), t, 100.+t)
        with self.assertRaisesRegex(ValueError, '超过 4 秒'):
            c.step(state_at(5.2, [.21,0.,.3]), 5.2, 105.2)

    def test_reconfirmation_never_masks_live_sensor_failure(self):
        c = capture_at_start()
        s = state_at(1.1, [.02,0.,.3], valid=False)
        s['live'] = False
        with self.assertRaisesRegex(ValueError, '实时机身'):
            c.step(s, 1.1, 101.1)
        self.assertFalse(c.pending)

    def test_interrupted_capture_remains_on_disk_but_is_not_runnable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            journal = TeachingJournal(path, archive().map_id)
            c = capture_at_start(journal)
            journal.write(kind='raw', world_body=state_at(1.1,[.02,0.,.3])['body'].tolist(), source_stamp=101.1)
            c.step(state_at(1.1, [.02,0.,.3], valid=False), 1.1, 101.1)
            journal.write(kind='interrupted', reason='test interruption')
            # Readable from disk before shutdown, including accepted prefix.
            rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
            self.assertEqual([row['kind'] for row in rows], ['header','accepted','raw','interrupted'])
            self.assertFalse(rows[0]['complete'])
            journal.close()
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                load_replay_route(archive(), journal.path)

    def test_new_route_is_used_for_execution_while_original_map_is_unchanged(self):
        m = archive()
        original = copy.deepcopy(m)
        r = record(m)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new_stairs.json'
            saved = r.save(path)
            loaded = load_replay_route(m, path)
            executed, ends = prepare_saved_replay(loaded, [0.,0.,.3], .3)
            np.testing.assert_array_equal(executed, saved.points)
            np.testing.assert_array_equal(executed[-1], [0.,1.,.8])
            self.assertEqual(ends, [len(executed)-1])
            np.testing.assert_array_equal(m.trajectory, original.trajectory)
            self.assertEqual(m.metadata, original.metadata)
            np.testing.assert_array_equal(load_replay_route(m).points[-1], [2.,0.,.3])

    def test_repeated_save_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'route.json'
            record(archive()).save(path)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                record(archive()).save(path)
            self.assertEqual(path.read_bytes(), before)

    def test_wrong_map_missing_or_incomplete_route_cannot_fall_back(self):
        m = archive()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'route.json'
            with self.assertRaises(ValueError):
                load_replay_route(m, path)
            record(m).save(path)
            data = json.loads(path.read_text())
            for field, value in [('map_id','different-map'), ('complete',False), ('frame','louti_world')]:
                row = dict(data, **{field:value})
                path.write_text(json.dumps(row))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_replay_route(m, path)

    def test_far_start_and_wrong_heading_rejected(self):
        for position, q in [([1.,0.,.3], [0.,0.,0.,1.]), ([0.,0.,.3], [0.,0.,1.,0.])]:
            with self.subTest(position=position, q=q), self.assertRaisesRegex(ValueError, '起点'):
                TeachingRoute(archive()).append(position, q, 100., 'a')

    def test_session_change_jump_time_gap_and_backward_time_latch_failure(self):
        for p, stamp, session in [([0.,0.,.3],100.1,'b'), ([1.,0.,.3],100.1,'a'),
                ([0.,0.,.3],101.,'a'), ([0.,0.,.3],99.9,'a')]:
            r = TeachingRoute(archive())
            r.append([0.,0.,.3], [0.,0.,0.,1.], 100., 'a')
            with self.assertRaises(ValueError):
                r.append(p, [0.,0.,0.,1.], stamp, session)
            with self.assertRaises(ValueError):
                r.append([0.,0.,.3], [0.,0.,0.,1.], 100.2, 'a')
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'route.json'
                with self.assertRaises(ValueError):
                    r.save(path)
                self.assertFalse(path.exists())

    def test_stationary_recording_is_not_a_runnable_route(self):
        r = TeachingRoute(archive())
        for i in range(10):
            r.append([0.,0.,.3], [0.,0.,0.,1.], 100.+i*.1, 'a')
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            r.save(Path(folder)/'route.json')

    def test_recording_requires_current_map_body_calibration_and_disarmed_gate(self):
        state = dict(status={'valid':True, 'map_id':'map', 'session_id':'s', 'calibration_verified':True},
            armed=False, armed_rx=10., live=True, live_rx=10., body=np.eye(4), body_stamp=100.,
            body_rx=10., status_rx=10., alignment=np.eye(4), alignment_rx=10., session='s')
        self.assertEqual(recording_blocker(state, 'map', 10.1, 100.1), '')
        for field, value in [('armed',True), ('armed_rx',9.), ('live',False), ('live_rx',9.),
                ('body_stamp',99.), ('body_rx',9.), ('alignment_rx',9.), ('session','new'),
                ('status_rx',9.), ('body',None), ('alignment',None)]:
            with self.subTest(field=field):
                self.assertTrue(recording_blocker(dict(state, **{field:value}), 'map', 10.1, 100.1))
        for field, value in [('valid',False), ('calibration_verified',False), ('map_id','wrong')]:
            changed = dict(state, status=dict(state['status'], **{field:value}))
            self.assertTrue(recording_blocker(changed, 'map', 10.1, 100.1))


if __name__ == '__main__':
    unittest.main()
