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
    def test_second_stair_flight_records_through_long_map_loss_in_one_frame(self):
        c = capture_at_start()
        expected = [[0.,0.,.3]]
        stamps = [101.]
        for i in range(1, 501):
            t = 1.+i*.1
            # First flight, landing turn, second flight; real Z is retained.
            if i <= 150:
                p = [i*.02, 0., .3+i*.008]
            elif i <= 200:
                p = [3., (i-150)*.02, 1.5]
            else:
                p = [3.-(i-200)*.01, 1., 1.5+(i-200)*.006]
            valid = i < 180 or i >= 480
            state = state_at(t, p, valid=valid, shift=.3 if i>=480 else 0.)
            label = c.step(state, t, 100.+t)
            expected.append(p); stamps.append(100.+t)
            if not valid:
                self.assertIn('按连续 LIO 记录', label)
        np.testing.assert_allclose(c.recorder.positions, expected)
        np.testing.assert_allclose(c.recorder.stamps, stamps)
        self.assertEqual(c.audit['map_unconfirmed_samples'], 300)
        self.assertAlmostEqual(c.audit['max_confirmed_correction_m'], .3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'second_flight.json'
            c.save(path)
            loaded = load_replay_route(c.recorder.map, path)
            np.testing.assert_allclose(loaded.points[-1], expected[-1])
            saved = json.loads(path.read_text())
            self.assertEqual(saved['recording_alignment']['map_unconfirmed_samples'], 300)
            np.testing.assert_allclose(saved['recording_alignment']['map_from_world'], np.eye(4))

    def test_q_saves_continuous_lio_even_if_map_audit_has_not_returned(self):
        c = capture_at_start()
        for i in range(1, 101):
            t = 1.+i*.1
            c.step(state_at(t, [i*.02,0.,.3], valid=False), t, 100.+t)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'still_unconfirmed.json'
            c.save(path)
            data = json.loads(path.read_text())
            self.assertEqual(data['recording_alignment']['map_unconfirmed_samples'], 100)
            self.assertEqual(data['recording_alignment']['map_confirmed_samples'], 1)
            self.assertTrue(data['complete'])
            self.assertIsNotNone(data['recording_alignment']['last_map_warning'])
            np.testing.assert_allclose(load_replay_route(c.recorder.map,path).points[-1], [2.,0.,.3])

    def test_anchor_requires_fresh_verified_start_and_is_not_updated_by_later_icp(self):
        c = TeachingCapture(TeachingRoute(archive()))
        for i in range(30):
            t = i*.1
            c.step(state_at(t,[0.,0.,.3],valid=False),t,100.+t)
        self.assertIsNone(c.anchor)
        self.assertFalse(c.recorder.positions)
        c.step(state_at(4.,[0.,0.,.3],shift=.1),4.,104.)
        c.step(state_at(5.,[0.,0.,.3],shift=.1),5.,105.)
        c.step(state_at(5.1,[.02,0.,.3],shift=1.),5.1,105.1)
        np.testing.assert_allclose(c.recorder.positions, [[.1,0.,.3],[.12,0.,.3]])
        self.assertAlmostEqual(c.audit['max_confirmed_correction_m'], .9)

    def test_missing_audit_worker_does_not_end_lio_capture(self):
        c = capture_at_start()
        for i in range(1, 101):
            t = 1.+i*.1
            state = state_at(t,[i*.02,0.,.3])
            state['status_rx'] = state['alignment_rx'] = 1.
            c.step(state,t,100.+t)
        self.assertEqual(len(c.recorder.positions),101)
        self.assertGreater(c.audit['map_unconfirmed_samples'],90)
        self.assertIn('地图复核未通过',c.step(state,t,100.+t))
        self.assertEqual(len(c.recorder.positions),101)  # duplicate source stamp ignored

    def test_capture_never_masks_live_failure_identity_change_or_pose_discontinuity(self):
        changes = [dict(live=False),dict(armed=True),dict(session='other'),
                   dict(body_stamp=103.), dict(body_stamp=100.9)]
        for change in changes:
            c = capture_at_start()
            state = state_at(1.1,[.02,0.,.3],valid=False); state.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.step(state,1.1,101.1)
            self.assertEqual(len(c.recorder.positions),1)
        for p in ([1.,0.,.3],[0.,0.,1.3]):
            c = capture_at_start()
            with self.assertRaisesRegex(ValueError,'跳变'):
                c.step(state_at(1.1,p,valid=False),1.1,101.1)
        for change in (dict(map_id='other'),dict(calibration_verified=False)):
            c = capture_at_start(); state = state_at(1.1,[.02,0.,.3],valid=False)
            state['status'].update(change)
            with self.assertRaises(ValueError): c.step(state,1.1,101.1)
        c = capture_at_start()
        with self.assertRaisesRegex(ValueError,'源时间中断'):
            c.step(state_at(2.,[.02,0.,.3],valid=False),2.,102.)

    def test_interrupted_capture_remains_on_disk_but_is_not_runnable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            journal = TeachingJournal(path, archive().map_id)
            c = capture_at_start(journal)
            journal.write(kind='raw', world_body=state_at(1.1,[.02,0.,.3])['body'].tolist(), source_stamp=101.1)
            c.step(state_at(1.1,[.02,0.,.3],valid=False),1.1,101.1)
            journal.write(kind='interrupted',reason='test interruption')
            rows = [json.loads(line) for line in journal.path.read_text().splitlines()]
            self.assertEqual([row['kind'] for row in rows], ['header','anchor','accepted','raw','accepted','interrupted'])
            self.assertFalse(rows[0]['complete']); journal.close()
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError): load_replay_route(archive(),journal.path)

    def test_loaded_anchor_provenance_cannot_claim_unverified_or_wrong_sample_counts(self):
        c = capture_at_start()
        for i in range(1,41):
            t = 1.+i*.1
            c.step(state_at(t,[i*.05,0.,.3],valid=False),t,100.+t)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'route.json'; c.save(path)
            saved = json.loads(path.read_text())
            for change in (dict(anchor_verified=False),dict(map_unconfirmed_samples=0),
                           dict(anchor_source_stamp=0.),dict(map_from_world=np.zeros((4,4)).tolist())):
                data = copy.deepcopy(saved); data['recording_alignment'].update(change)
                path.write_text(json.dumps(data))
                with self.subTest(change=change), self.assertRaises(ValueError): load_replay_route(archive(),path)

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
