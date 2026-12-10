#!/usr/bin/env python3
"""Exercise the replay follower on an isolated ROS graph, with no motor gate.

The only enabled commands are private simulated follower output. This test
refuses machines with any network interface other than loopback, launches no
Go2/API process, and rejects a publisher on the final motion or sport API topic.
It validates ROS callbacks/serialization and watchdog behavior, not real stairs.
"""
from array import array
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))


def require_isolation():
    try:
        interfaces = {name for _, name in socket.if_nameindex()}
    except OSError as exc:
        raise SystemExit('Replay ROS smoke cannot verify network isolation: ' + str(exc)) from exc
    if interfaces != {'lo'}:
        raise SystemExit('Replay ROS smoke requires --network none; found ' + repr(sorted(interfaces)))
    os.environ.update(ROS_DOMAIN_ID='198', ROS_LOCALHOST_ONLY='1',
                      RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    for key in ('CYCLONEDDS_URI', 'FASTRTPS_DEFAULT_PROFILES_FILE'):
        os.environ.pop(key, None)


def fixture_config(directory):
    """Synthetic calibration files exist only to validate the no-hardware CLI."""
    directory = Path(directory)
    (directory / 'mount.json').write_text(json.dumps({'parent': 'base_link', 'child': 'synthetic_lidar',
        'xyz': [0., 0., 0.], 'xyzw': [0., 0., 0., 1.]}))
    (directory / 'livox.json').write_text('{}\n')
    (directory / 'fastlio.yaml').write_text(yaml.safe_dump({'/**': {'ros__parameters': {'mapping': {
        'extrinsic_T': [0., 0., 0.], 'extrinsic_R': np.eye(3).reshape(-1).tolist()}}}}))
    path = directory / 'robot.yaml'
    path.write_text(yaml.safe_dump({'schema': 1,
        'body_from_lidar_file': str(directory / 'mount.json'),
        'livox_config_file': str(directory / 'livox.json'),
        'fastlio_config_file': str(directory / 'fastlio.yaml'),
        'max_vx': .2, 'max_vy': .08, 'max_yaw': .35,
        'body_height_m': .4, 'corridor_radius_m': .2, 'start_tolerance_m': .3}))
    return path


def main():
    require_isolation()  # Before importing ROS or creating any child process.
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Bool, String

    with tempfile.TemporaryDirectory(prefix='louti-replay-ros-smoke-') as folder:
        directory = Path(folder)
        config = fixture_config(directory)
        rclpy.init()

        class Probe(Node):
            def __init__(self):
                super().__init__('louti_replay_isolated_probe')
                self.session, self.route_id = str(uuid.uuid4()), None
                self.enabled, self.inputs, self.advance, self.obstacle = False, True, False, False
                self.cloud_mode = 'continuous'
                self.x, self.last_publish = 0., time.monotonic()
                self.source_delay = 0.
                self.status, self.commands, self.final_commands = {}, [], []
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.session_pub = self.create_publisher(String, '/louti/session_id', latched)
                self.body_pub = self.create_publisher(Odometry, '/louti/body_odom', qos_profile_sensor_data)
                self.cloud_pub = self.create_publisher(PointCloud2, '/louti/lio/cloud_world', qos_profile_sensor_data)
                self.execution_pub = self.create_publisher(Bool, '/louti/patrol/execution_enabled', 1)
                self.create_subscription(String, '/louti/replay/status', self.on_status, 10)
                self.create_subscription(Twist, '/louti/patrol/scan_cmd', self.on_command, 10)
                self.create_subscription(Twist, '/louti/cmd_vel', self.final_commands.append, 10)
                xx, yy = np.meshgrid(np.arange(-.5, 1.01, .1), np.arange(-.5, .51, .1))
                self.floor = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size))).astype('<f4')
                self.create_timer(.05, self.publish)

            def on_status(self, message):
                value = json.loads(message.data)
                if value.get('route_id') == self.route_id:
                    self.status = value

            def on_command(self, message):
                values = (message.linear.x, message.linear.y, message.linear.z,
                          message.angular.x, message.angular.y, message.angular.z)
                self.commands.append((time.monotonic(), self.x, values))

            def publish(self):
                now = time.monotonic()
                elapsed, self.last_publish = now-self.last_publish, now
                if self.advance:
                    self.x = min(.6, self.x + min(.02, max(0., elapsed)*.15))
                self.session_pub.publish(String(data=self.session))
                self.execution_pub.publish(Bool(data=self.enabled))
                if not self.inputs:
                    return
                stamp = (self.get_clock().now()-Duration(seconds=self.source_delay)).to_msg()
                body = Odometry()
                body.header.stamp, body.header.frame_id, body.child_frame_id = stamp, 'louti_world', 'louti_base'
                body.pose.pose.position.x, body.pose.pose.position.z = self.x, .4
                body.pose.pose.orientation.w = 1.
                self.body_pub.publish(body)
                if self.cloud_mode == 'hold':
                    return
                points = (np.vstack((self.floor, [[self.x+.25+i*.002, 0., .4] for i in range(8)])).astype('<f4')
                          if self.obstacle else self.floor)
                cloud = PointCloud2()
                cloud.header.stamp, cloud.header.frame_id = stamp, 'louti_world'
                cloud.height, cloud.width = 1, len(points)
                cloud.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                                for i, name in enumerate(('x', 'y', 'z'))]
                cloud.point_step, cloud.row_step, cloud.is_dense = 12, 12*len(points), True
                cloud.data = array('B', points.tobytes())
                self.cloud_pub.publish(cloud)
                if self.cloud_mode == 'once':
                    self.cloud_mode = 'hold'

        probe = Probe()
        child = None
        stream = None
        paths = []

        def no_hardware_outputs():
            assert not probe.final_commands, 'Follower published to final /louti/cmd_vel'
            assert probe.count_publishers('/louti/cmd_vel') == 0, 'Unexpected final command publisher'
            assert probe.count_publishers('/api/sport/request') == 0, 'Unexpected sport API publisher'

        def spin_until(predicate, timeout, description):
            deadline = time.monotonic()+timeout
            while time.monotonic() < deadline:
                rclpy.spin_once(probe, timeout_sec=.01)
                if child is not None and child.poll() is not None:
                    raise AssertionError(f'Follower exited: {child.returncode}')
                no_hardware_outputs()
                if predicate():
                    return
            raise AssertionError(description + '; status=' + json.dumps(probe.status, ensure_ascii=False))

        def spin_for(seconds):
            end = time.monotonic()+seconds
            spin_until(lambda: time.monotonic() >= end, seconds+1., 'Timed wait failed')

        def stop_child():
            nonlocal child, stream
            if child is not None:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=3.)
                child = None
            if stream is not None:
                stream.close()
                stream = None

        def start_case(name, source_delay=0.):
            nonlocal child, stream
            stop_child()
            probe.enabled, probe.inputs, probe.advance, probe.obstacle = False, True, False, False
            probe.cloud_mode = 'continuous'
            probe.session, probe.route_id = str(uuid.uuid4()), name
            probe.x, probe.last_publish = 0., time.monotonic()
            probe.source_delay = source_delay
            probe.status, probe.commands = {}, []
            (directory/'sessions').mkdir(exist_ok=True)
            route = directory / 'sessions' / (name+'.yaml')
            route.write_text(yaml.safe_dump({'schema': 1, 'frame': 'louti_world',
                'session_id': probe.session, 'map_id': 'synthetic-replay-map',
                'footprint_radius_m': .22, 'obstacle_inflation_m': .02,
                'body_waypoints': [[round(float(x), 3), 0., .4] for x in np.linspace(0., .6, 7)]}))
            log = directory / (name+'.log')
            paths.append(log)
            stream = log.open('w')
            env = dict(os.environ, PYTHONPATH=':'.join((str(ROOT), str(ROOT/'src/louti_bringup'),
                          str(ROOT/'visualization'), os.environ.get('PYTHONPATH', ''))),
                       HOME=str(directory/'home'), ROS_HOME=str(directory/'ros'),
                       ROS_LOG_DIR=str(directory/'ros/log'))
            for key in ('HOME', 'ROS_HOME', 'ROS_LOG_DIR'):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            child = subprocess.Popen([sys.executable, '-m', 'louti_bringup.replay_follower',
                                      '--route-file', str(route), '--config', str(config)],
                                     env=env, cwd=str(ROOT), stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            spin_until(lambda: probe.status.get('ready') is True and len(probe.commands) >= 5,
                       12., 'Disabled follower did not become ready')
            assert probe.status.get('session_id') == probe.session
            assert probe.status.get('route_id') == name
            assert abs(probe.status['total_m']-.6) < 1e-6
            assert all(all(abs(v) < 1e-9 for v in command[2]) for command in probe.commands), \
                'Follower moved before isolated fixture execution was enabled'

        def begin_private_execution():
            probe.commands = []
            probe.enabled = True
            spin_until(lambda: any(values[0] > .001 for _, _, values in probe.commands),
                       3., 'Enabled follower did not emit a private forward command')

        def require_zero_hold(seconds=.4):
            # Drain an already-in-flight command before asserting future output.
            spin_for(.12)
            probe.commands = []
            spin_for(seconds)
            assert len(probe.commands) >= 3, 'Follower stopped its zero heartbeat'
            assert all(all(abs(v) < 1e-9 for v in values) for _, _, values in probe.commands), \
                'Follower emitted nonzero command after stop/arrival'

        try:
            start_case('continuous', source_delay=.535)
            begin_private_execution()
            probe.advance = True
            spin_until(lambda: probe.status.get('completed') is True, 8., 'Replay did not finish ordered route')
            probe.advance = False
            intermediate = [values for _, x, values in probe.commands if .15 <= x <= .4]
            assert len(intermediate) >= 10, 'Insufficient intermediate-route observations'
            assert all(values[0] > .001 for values in intermediate), 'Intermediate vertex caused a dwell/stop'
            assert probe.status.get('ready') is True, 'Completion must remain distinguishable from fault'
            require_zero_hold()

            start_case('stale_input')
            begin_private_execution()
            probe.inputs = False
            spin_until(lambda: probe.status.get('ready') is False, 2., 'Stale pose/cloud did not stop replay')
            assert probe.status.get('reason'), 'Stale stop lacks an operator reason'
            require_zero_hold()
            probe.inputs = True
            require_zero_hold(.6)
            assert probe.status.get('ready') is False, 'Input recovery automatically resumed a failed replay'

            start_case('single_frame_eight_points')
            begin_private_execution()
            probe.obstacle, probe.cloud_mode = True, 'once'
            spin_until(lambda: '孤立飘点' in probe.status.get('reason', ''), 2.,
                       'Eight-point transient was not held for confirmation')
            assert probe.status.get('ready') is True, probe.status
            assert probe.status['command'] == [0., 0., 0.], probe.status
            probe.obstacle, probe.cloud_mode = False, 'continuous'
            spin_until(lambda: probe.status.get('tracking', {}).get('transient_clouds_filtered') == 1
                       and probe.status.get('command', [0.])[0] > .001,
                       2., 'A fresh clear scan did not release the transient hold')
            assert probe.status.get('ready') is True, probe.status

            start_case('new_obstacle')
            begin_private_execution()
            probe.obstacle = True
            spin_until(lambda: probe.status.get('ready') is False, 2., 'New body-height obstacle did not stop replay')
            assert '障碍' in probe.status.get('reason', ''), probe.status
            require_zero_hold()
            evidence = directory/'obstacles/new_obstacle.npz'
            assert evidence.is_file(), 'Obstacle stop did not save its evidence'
            with np.load(evidence, allow_pickle=False) as saved:
                snapshot = json.loads(str(saved['snapshot_json']))
                assert snapshot['command'] == [0., 0., 0.]
                assert snapshot['tracking']['obstacle']['hit_count'] == 8
            probe.obstacle = False
            require_zero_hold(.6)
            assert probe.status.get('ready') is False, 'Removing an obstacle automatically resumed replay'
            print('PASS: 535 ms source delay, disabled preparation, continuous private commands, endpoint zero, transient eight-point hold/release, persistent obstacle evidence and stale latching; no actuator publishers')
        except BaseException:
            for path in paths:
                print('\n--- '+path.name+' ---\n'+path.read_text(errors='replace')[-18000:], file=sys.stderr)
            raise
        finally:
            stop_child()
            probe.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
