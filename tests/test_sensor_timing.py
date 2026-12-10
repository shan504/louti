"""Replay delay tolerance across the real freshness guards; no motor process."""
import ast
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from louti_bringup.body_settling import BodySettling
from louti_bringup.patrol_localization import AlignmentTracker, SeedReceipt, operator_feedback
from louti_bringup.safety import SafetyGate, Limits
from louti_bringup.sensor_timing import sensor_timing, odometry_problem
from louti_bringup.configuration import motion_profile

ROOT = Path(__file__).resolve().parents[1]


def mission_method(name):
    tree = ast.parse((ROOT/'src/louti_bringup/louti_bringup/patrol_mission.py').read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'PatrolNode')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    def twist():
        return SimpleNamespace(linear=SimpleNamespace(x=0., y=0.), angular=SimpleNamespace(z=0.))
    namespace = dict(odometry_problem=odometry_problem, math=math,
        time=SimpleNamespace(monotonic=lambda: 1.1), Twist=twist,
        Bool=lambda **kw: SimpleNamespace(**kw), String=lambda **kw: SimpleNamespace(**kw))
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<real-mission>', 'exec'), namespace)
    return namespace[name]


class SensorTimingTests(unittest.TestCase):
    def test_profiles_are_bounded_and_other_modes_are_unchanged(self):
        replay = sensor_timing('replay')
        self.assertEqual((replay.odom, replay.cloud, replay.map_cloud), (.7, .9, .9))
        self.assertEqual(sensor_timing(), sensor_timing('patrol'))
        self.assertEqual(sensor_timing().odom, .3)
        self.assertEqual(sensor_timing().cloud, .5)
        self.assertEqual(replay.raw_stream_timeout, .8)
        self.assertEqual(sensor_timing().raw_stream_timeout, .5)
        with self.assertRaises(ValueError):
            sensor_timing('unbounded')

    def test_real_elevator_launch_passes_same_profile_to_adapter_and_gate(self):
        path = ROOT/'src/louti_bringup/launch/elevator.launch.py'
        function = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'setup')
        with tempfile.TemporaryDirectory() as folder:
            mount, fastlio = Path(folder)/'mount.json', Path(folder)/'fastlio.yaml'
            mount.write_text(json.dumps({'child':'test_lidar'}))
            fastlio.write_text(yaml.safe_dump({'/**':{'ros__parameters':{'mapping':{
                'extrinsic_T':[0., 0., 0.], 'extrinsic_R':np.eye(3).ravel().tolist()}}}}))
            cfg = dict(fastlio_config_file=str(fastlio), body_from_lidar_file=str(mount),
                       max_vx=.2, max_vy=.08, max_yaw=.35)
            for profile in ('mapping', 'replay'):
                def launch_config(name):
                    return SimpleNamespace(perform=lambda ctx: profile if name == 'runtime_profile' else 'unused')
                namespace = dict(Path=Path, yaml=yaml, robot_config=lambda p: cfg, motion_profile=motion_profile,
                    sensor_timing=sensor_timing, LaunchConfiguration=launch_config,
                    driver_frequency=lambda p: 10., get_package_share_directory=lambda p: folder,
                    Node=lambda **kw: kw, RegisterEventHandler=lambda e: {},
                    OnProcessExit=lambda **kw: {}, EmitEvent=lambda **kw: {}, Shutdown=lambda **kw: {})
                exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
                nodes = {n['executable']:n for n in namespace['setup'](None) if 'executable' in n}
                timing = sensor_timing(profile)
                self.assertEqual(nodes['body_adapter']['parameters'][0]['odom_timeout_sec'], timing.odom)
                self.assertEqual(nodes['sensor_clock']['parameters'][0],
                                 {'stream_timeout_sec':timing.raw_stream_timeout})
                gate = nodes['control_gate']['parameters'][0]
                self.assertEqual((gate['odom_timeout_sec'], gate['cloud_timeout_sec']), (timing.odom, timing.cloud))
                self.assertNotIn('cmd_timeout_sec', gate)
                self.assertEqual(gate['max_vx'], .3 if profile == 'replay' else .2)

    def test_replay_motion_profile_does_not_change_mapping_limits(self):
        cfg = {'max_vx':.2, 'max_vy':.08, 'max_yaw':.35, 'corridor_radius_m':.2}
        for profile in ('mapping', 'patrol'):
            self.assertEqual(motion_profile(cfg, profile), cfg)
        replay = motion_profile(cfg, 'replay')
        self.assertEqual(replay['max_vx'], .3)
        self.assertEqual(replay['corridor_radius_m'], .4)
        self.assertEqual(motion_profile(dict(cfg, replay_corridor_radius_m=.25), 'replay')['corridor_radius_m'], .25)
        self.assertEqual(cfg['max_vx'], .2)
        self.assertEqual(cfg['corridor_radius_m'], .2)
        for key in ('replay_max_vx', 'replay_corridor_radius_m'):
            for value in (0., math.nan, math.inf, True, .51):
                with self.assertRaises(ValueError):
                    motion_profile(dict(cfg, **{key:value}), 'replay')

    def test_ten_hz_delayed_lio_stays_ready_but_dropped_stream_expires(self):
        timing = sensor_timing('replay')
        for delay in (.35, .45, .535, .61):
            with self.subTest(delay=delay):
                clock = BodySettling(max_age=timing.odom)
                for i in range(31):
                    t = i*.1
                    self.assertTrue(clock.observe(1000+t-delay, 1000+t, 100+t, True))
                    valid = clock.healthy(1000+t+.08, 100+t+.08, True)
                    if i >= 20:
                        self.assertTrue(valid, clock.reason)
                self.assertAlmostEqual(clock.last_stamp, 1003.-delay)
                expiry = 3.-delay+timing.odom+.001
                self.assertFalse(clock.healthy(1000+expiry, 100+expiry, True))
                self.assertIn('age=0.701s', clock.reason)
                self.assertIn('limit=0.700s', clock.reason)
                self.assertFalse(clock.ready)

    def test_gate_accepts_bounded_source_delay_without_extending_command_watchdog(self):
        timing = sensor_timing('replay')
        gate = SafetyGate(Limits(odom_timeout=timing.odom, cloud_timeout=timing.cloud))
        def refresh(now, odom_age=.63):
            for name, age in [('odom', odom_age), ('cloud', .82), ('route', 0.), ('localization', 0.)]:
                gate.update_sensor(name, now-age, True)
        refresh(10.)
        gate.update_command(10., 0., 0., 0.)
        self.assertTrue(gate.arm(10.)[0])
        gate.update_command(10.01, .1, 0., 0.)
        refresh(10.02)
        self.assertEqual(gate.step(10.02).kind, 'move')
        refresh(10.28)
        self.assertEqual(gate.step(10.28).kind, 'stop')
        self.assertEqual(gate.reason, 'stale command')
        gate = SafetyGate(Limits(odom_timeout=timing.odom, cloud_timeout=timing.cloud))
        refresh(20., odom_age=.701)
        self.assertFalse(gate.arm(20.)[0])
        self.assertEqual(gate.blocking_reason(20.), 'stale odom')

    def test_map_matching_does_not_drop_valid_alignment_for_bounded_replay_delay(self):
        timing = sensor_timing('replay')
        tracker = AlignmentTracker(seed=np.eye(4), matrix=np.eye(4), session='s',
                                   valid=True, locked=True, accepted_at=10., reason='ready')
        self.assertTrue(tracker.current(10.1, cloud_age=.82, odom_age=.63, live_valid=True,
                                       odom_timeout=timing.odom, cloud_timeout=timing.map_cloud))
        state = operator_feedback(tracker, SeedReceipt(), 10.1, valid=True,
            body_present=True, live_valid=True, cloud_age=.82, odom_age=.63,
            registration_running=False, odom_timeout=timing.odom, cloud_timeout=timing.map_cloud)
        self.assertEqual(state['waiting_for'], [])
        self.assertFalse(tracker.current(10.2, cloud_age=.1, odom_age=.701, live_valid=True,
                                        odom_timeout=timing.odom, cloud_timeout=timing.map_cloud))
        self.assertFalse(tracker.valid)

    def test_future_clock_and_receipt_silence_remain_invalid(self):
        for source, receipt in [(-.101, .01), (.701, .01), (.1, .701), (math.nan, .01)]:
            self.assertTrue(odometry_problem(source, receipt, sensor_timing('replay').odom))
        self.assertEqual(odometry_problem(.63, .1, .7), '')

    def test_real_mission_healthy_and_diagnostic_share_replay_budget(self):
        node = SimpleNamespace(timing=sensor_timing('replay'), pose=np.eye(4), alignment=np.eye(4),
            session='s', map_valid=True, body_valid=True, pose_rx=10., pose_stamp=100.,
            alignment_rx=10., map_valid_rx=10., body_valid_rx=10., map_status_rx=10.,
            map=SimpleNamespace(map_id='map-A'), map_status={'map_id':'map-A', 'session_id':'s'},
            body_status='ready', body_status_rx=10.,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(100.63e9))))
        self.assertTrue(mission_method('healthy')(node, 10.1))
        node.timing = sensor_timing('mapping')
        self.assertFalse(mission_method('healthy')(node, 10.1))
        self.assertIn('age=0.630s', mission_method('health_reason')(node, 10.1))
        node.timing = sensor_timing('replay')
        node.body_valid = False
        self.assertFalse(mission_method('healthy')(node, 10.1))
        reason = mission_method('health_reason')(node, 10.1)
        self.assertIn('实时里程计无效', reason)
        self.assertNotIn('ready', reason)

    def test_real_tick_preserves_failure_reason_and_only_waits_before_arm(self):
        for phase, attempted, deadline, expected_phase in [
                ('running', True, 5., 'fault'), ('ready', False, 5., 'ready'),
                ('ready', True, 5., 'fault'), ('ready', False, 1., 'fault')]:
            with self.subTest(phase=phase, attempted=attempted, deadline=deadline):
                failures, outputs = [], []
                mission = SimpleNamespace(phase=phase, reason='ready', index=0, active=True,
                    path=np.array([[0., 0., .4], [1., 0., .4]]), check_route=lambda *a: (True, 'ready'))
                def fail(reason):
                    failures.append(reason)
                    mission.phase, mission.reason = 'fault', reason
                publisher = SimpleNamespace(publish=outputs.append)
                node = SimpleNamespace(mission=mission, execution_mode='replay', last_tick=1.,
                    reap_scan=lambda now: None, arm_future=None, armed=False, pending_start=None,
                    healthy=lambda now: False, health_reason=lambda now: '里程计源时间超限：age=0.520s',
                    ownership_valid=lambda: True, pose=np.eye(4), session='s', alignment=np.eye(4),
                    map_status={'locked':True, 'alignment_generation':1}, lock_generation=1,
                    fail=fail, scan_process=None, scan_rx=0., replay_ready=lambda now: (True, ''),
                    arm_attempted=attempted, arm_accepted_at=None, arm_deadline=deadline,
                    execution_pub=publisher, route_valid_pub=publisher, route_status_pub=publisher,
                    active_pub=publisher, command_pub=publisher, last_status_at=1.,
                    get_logger=lambda: SimpleNamespace(error=lambda reason: self.fail(reason)))
                mission_method('tick')(node)
                self.assertEqual(mission.phase, expected_phase)
                if expected_phase == 'fault':
                    self.assertEqual(len(failures), 1)
                    self.assertIn('age=0.520s', failures[0])
                    self.assertNotEqual(failures[0], 'ready')
                else:
                    self.assertEqual(failures, [])
                    self.assertFalse(node.arm_attempted)
                self.assertEqual((outputs[-1].linear.x, outputs[-1].linear.y, outputs[-1].angular.z), (0., 0., 0.))


if __name__ == '__main__':
    unittest.main()
