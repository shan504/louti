#!/usr/bin/env python3
"""Isolated ROS transport test for floor clicks, map localization and queueing.

Run only in a container with ``--network none``. No start/resume action is ever
published. A fake arm service rejects every true request, and the test fails if
any process tries to arm or emits a nonzero motion command. The test deliberately
does not claim to validate real stair support or robot locomotion.
"""
from array import array
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
sys.path.insert(0, str(ROOT / 'visualization'))


def require_isolation():
    try:
        interfaces = {name for _, name in socket.if_nameindex()}
    except OSError as exc:
        raise SystemExit('Refusing patrol ROS smoke test: cannot verify network isolation: '+str(exc)) from exc
    if interfaces != {'lo'}:
        raise SystemExit('Refusing patrol ROS smoke test outside --network none; '
                         f'found interfaces: {sorted(interfaces)}')
    os.environ.update(ROS_DOMAIN_ID='197', ROS_LOCALHOST_ONLY='1',
                      RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    for name in ('CYCLONEDDS_URI', 'FASTRTPS_DEFAULT_PROFILES_FILE'):
        os.environ.pop(name, None)


def create_fixture(root):
    """A deterministic room and two supported floor graphs, with a 3-D stair."""
    import yaml
    from louti_bringup.patrol_map import write_map
    root = Path(root)
    saved = root / 'map'
    rng = np.random.default_rng(29)
    count = 1000
    x, y, z = rng.uniform(-3, 4, count), rng.uniform(-2, 3, count), rng.uniform(0, 2.8, count)
    room = np.vstack((np.column_stack((x, y, np.zeros(count))),
                      np.column_stack((np.full(count, -3.), y, z)),
                      np.column_stack((x, np.full(count, 3.), z)),
                      np.column_stack((np.full(count, 4.), y*.6, z*.75))))
    support_x, support_y = np.meshgrid(np.arange(-1.5, 1.501, .05), np.arange(-1.5, 1.501, .05))
    support = np.column_stack((support_x.ravel(), support_y.ravel(), np.zeros(support_x.size)))
    cloud = np.vstack((room, room + [0., 0., 3.], support, support + [0., 0., 3.]))
    cloud = np.column_stack((cloud, np.full(len(cloud), 50.))).astype('f4')
    nodes, floor_ids, edges = [], [], []
    # Floor cells are actual body-height poses, not flattened ground points.
    for floor_index, body_z in enumerate((.4, 3.4)):
        offset = len(nodes)
        axis = np.arange(-1.05, 1.051, .15)
        for yy in axis:
            for xx in axis:
                nodes.append((xx, yy, body_z))
                floor_ids.append(floor_index)
        width = len(axis)
        for row in range(width):
            for col in range(width):
                current = offset+row*width+col
                if col+1 < width:
                    edges.append((current, current+1))
                if row+1 < width:
                    edges.append((current, current+width))
    nodes = np.array(nodes, dtype=float)
    a = int(np.argmin(np.linalg.norm(nodes-[1.05, 0., .4], axis=1)))
    b = int(np.argmin(np.linalg.norm(nodes-[1.05, 0., 3.4], axis=1)))
    # A dog-leg staircase avoids a fictitious vertical edge at the same XY.
    stair = np.vstack((np.linspace(nodes[a], [3.3, 0., 1.9], 21),
                       np.linspace([3.3, 0., 1.9], nodes[b], 21)[1:]))
    route = np.vstack(([0., 0., .4], np.linspace([0., 0., .4], nodes[a], 9)[1:], stair[1:],
                       np.linspace(nodes[b], [0., 0., 3.4], 9)[1:]))
    last = a
    for point in stair[1:-1]:
        index = len(nodes)
        nodes = np.vstack((nodes, point))
        floor_ids.append(-1)
        edges.append((last, index))
        last = index
    edges.append((last, b))
    floors = [{'id': 'floor_1', 'label': '一楼', 'z': 0., 'body_z': .4, 'body_height': .4},
              {'id': 'floor_2', 'label': '二楼', 'z': 3., 'body_z': 3.4, 'body_height': .4}]
    metadata = {'calibration': {'imu_from_lidar': np.eye(4).tolist(),
                                'lidar_from_body': np.eye(4).tolist(),
                                'imu_from_body': np.eye(4).tolist()},
                'source': 'isolated synthetic smoke fixture; no real robot'}
    write_map(saved, cloud, route, np.tile([0., 0., 0., 1.], (len(route), 1)), floors,
              nodes, np.asarray(edges, dtype='i4'), np.asarray(floor_ids, dtype='i2'), metadata)
    (root / 'mount.json').write_text(json.dumps({'parent': 'base_link', 'child': 'livox_frame',
                                               'xyz': [0., 0., 0.], 'xyzw': [0., 0., 0., 1.]}))
    (root / 'livox.json').write_text('{}\n')
    (root / 'fastlio.yaml').write_text(yaml.safe_dump({'/**': {'ros__parameters': {'mapping': {
        'extrinsic_T': [0., 0., 0.], 'extrinsic_R': np.eye(3).reshape(-1).tolist()}}}}))
    config = root / 'robot.yaml'
    config.write_text(yaml.safe_dump({'schema': 1,
        'body_from_lidar_file': str(root/'mount.json'), 'livox_config_file': str(root/'livox.json'),
        'fastlio_config_file': str(root/'fastlio.yaml'), 'max_vx': .2, 'max_vy': .08,
        'max_yaw': .35, 'corridor_radius_m': .2, 'start_tolerance_m': .3, 'body_height_m': .4}))
    return saved, config, room


def main():
    require_isolation()  # Must precede any ROS import or subprocess.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Bool, String
    from std_srvs.srv import SetBool
    from visualization_msgs.msg import Marker, MarkerArray
    from louti_bringup.patrol_map import PatrolMap
    from louti_bringup.geometry import transform

    with tempfile.TemporaryDirectory(prefix='louti-patrol-ros-smoke-') as directory:
        test_root = Path(directory)
        saved, config, room = create_fixture(test_root)
        archive = PatrolMap(saved)
        children, logs = [], []
        rclpy.init()

        class Probe(Node):
            def __init__(self):
                super().__init__('louti_patrol_isolated_probe')
                self.session = str(uuid.uuid4())
                self.received, self.goals, self.seeds, self.arm_requests, self.nonzero = {}, [], [], [], []
                self.texts, self.acks, self.floor_markers = {}, [], []
                self.inputs_enabled = True
                self.alignment = None
                latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.session_pub = self.create_publisher(String, '/louti/session_id', latched)
                self.body_pub = self.create_publisher(Odometry, '/louti/body_odom', qos_profile_sensor_data)
                self.cloud_pub = self.create_publisher(PointCloud2, '/louti/lio/cloud_registered', qos_profile_sensor_data)
                self.live_pub = self.create_publisher(Bool, '/louti/localization_valid', 10)
                self.armed_pub = self.create_publisher(Bool, '/louti/armed', 10)
                self.gate_pub = self.create_publisher(String, '/louti/gate_status', 10)
                self.floor_pub = self.create_publisher(String, '/louti/patrol/floor', 10)
                self.seed_pub = self.create_publisher(PoseWithCovarianceStamped, '/louti/patrol/initialpose', 10)
                self.goal_pub = self.create_publisher(PoseStamped, '/louti/patrol/goal', 10)
                for topic in ('display_status', 'localization_status', 'status'):
                    self.create_subscription(String, '/louti/patrol/'+topic,
                        lambda msg, key=topic: self.received.__setitem__(key, json.loads(msg.data)), 10)
                for topic in ('ui_state', 'ui_queue', 'ui_feedback'):
                    self.create_subscription(String, '/louti/patrol/'+topic,
                        lambda msg, key=topic: self.texts.__setitem__(key, msg.data), latched)
                self.create_subscription(String, '/louti/patrol/ack',
                    lambda msg: self.acks.append(json.loads(msg.data)), latched)
                self.create_subscription(MarkerArray, '/louti/patrol/floor_goals',
                    lambda msg: setattr(self, 'floor_markers', list(msg.markers)), latched)
                self.create_subscription(String, '/louti/patrol/goal_request',
                    lambda msg: self.goals.append(json.loads(msg.data)), 10)
                self.create_subscription(PoseWithCovarianceStamped, '/louti/patrol/initialpose_map', self.seeds.append, 10)
                self.create_subscription(Twist, '/louti/cmd_vel', self.velocity, 10)
                self.create_subscription(TransformStamped, '/louti/patrol/alignment', self.align, latched)
                self.create_service(SetBool, '/louti/arm', self.arm)
                self.map_world = transform([.7, -.4, .3], [0., 0., math.sin(.08), math.cos(.08)])
                self.world_body = np.linalg.inv(self.map_world) @ transform([0., 0., .4], [0., 0., 0., 1.])
                inverse = np.linalg.inv(self.map_world)
                points = room @ inverse[:3, :3].T + inverse[:3, 3]
                self.cloud = PointCloud2()
                self.cloud.header.frame_id = 'louti_world'
                self.cloud.height, self.cloud.width = 1, len(points)
                self.cloud.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                                     for i, name in enumerate(('x', 'y', 'z', 'intensity'))]
                self.cloud.point_step, self.cloud.row_step, self.cloud.is_dense = 16, 16*len(points), True
                self.cloud.data = array('B', np.column_stack((points, np.full(len(points), 50.))).astype('<f4').tobytes())
                self.create_timer(.05, self.publish)

            def velocity(self, message):
                if any(abs(value) > 1e-9 for value in (message.linear.x, message.linear.y, message.linear.z,
                                                      message.angular.x, message.angular.y, message.angular.z)):
                    self.nonzero.append(message)

            def align(self, message):
                p, q = message.transform.translation, message.transform.rotation
                self.alignment = transform([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])

            def arm(self, request, response):
                self.arm_requests.append(bool(request.data))
                response.success = not request.data
                response.message = 'Isolated smoke fixture rejects all arming'
                return response

            def publish(self):
                self.session_pub.publish(String(data=self.session))
                self.armed_pub.publish(Bool(data=False))
                self.gate_pub.publish(String(data=json.dumps({'armed': False, 'ready_to_arm': False,
                    'blocking': 'isolated smoke test never enables movement', 'reason': 'test'})))
                if not self.inputs_enabled:
                    return
                from louti_bringup.geometry import matrix_quaternion
                stamp = self.get_clock().now().to_msg()
                odom = Odometry()
                odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, 'louti_world', 'louti_base'
                p, q = odom.pose.pose.position, odom.pose.pose.orientation
                p.x, p.y, p.z = map(float, self.world_body[:3, 3])
                q.x, q.y, q.z, q.w = map(float, matrix_quaternion(self.world_body[:3, :3]))
                self.body_pub.publish(odom)
                self.cloud.header.stamp = stamp
                self.cloud_pub.publish(self.cloud)
                self.live_pub.publish(Bool(data=True))

        probe = Probe()
        browser_offset_ns = 120_000_000_000
        clock_url = 'http://127.0.0.1:8767'
        # Ignore inherited HTTP proxies: this is a loopback-only isolated test.
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def browser_stamp(age_seconds=0.):
            stamp = probe.get_clock().now().to_msg()
            value = (stamp.sec*1_000_000_000+stamp.nanosec+browser_offset_ns
                     -round(age_seconds*1_000_000_000))
            stamp.sec, stamp.nanosec = divmod(value, 1_000_000_000)
            return stamp

        def clock_request(path, payload=None):
            body = None if payload is None else json.dumps(payload).encode()
            request = urllib.request.Request(clock_url+path, data=body,
                headers={'Content-Type': 'application/json', 'Origin': clock_url})
            with http.open(request, timeout=2.) as response:
                return json.load(response)

        def calibrate_browser():
            challenge = clock_request('/challenge')
            result = clock_request('/calibrate', {'nonce': challenge['nonce'],
                'client_time_ms': round((probe.get_clock().now().nanoseconds+browser_offset_ns)/1_000_000)})
            assert result['ready'], result
            assert abs(result['offset_seconds']+browser_offset_ns*1e-9) < .1, result
            return result

        def child(command, name):
            path = test_root / (name+'.log')
            stream = path.open('w')
            env = dict(os.environ)
            env['PYTHONPATH'] = ':'.join([str(ROOT), str(ROOT/'src/louti_bringup'),
                                         str(ROOT/'visualization'), env.get('PYTHONPATH', '')])
            env['HOME'] = str(test_root/'home')
            env['ROS_HOME'] = str(test_root/'ros')
            env['ROS_LOG_DIR'] = str(test_root/'ros/log')
            for key in ('HOME', 'ROS_HOME', 'ROS_LOG_DIR'):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       cwd=str(ROOT), start_new_session=True)
            children.append((name, process, stream))
            logs.append(path)

        def stop_child(name):
            matches = [item for item in children if item[0] == name]
            assert len(matches) == 1, 'Expected exactly one child named '+name
            item = matches[0]
            _, process, stream = item
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3.)
            stream.close()
            children.remove(item)

        def until(predicate, seconds, description):
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                rclpy.spin_once(probe, timeout_sec=.05)
                for name, process, _ in children:
                    if process.poll() is not None:
                        raise AssertionError(f'{name} exited with {process.returncode}')
                if probe.nonzero or any(probe.arm_requests):
                    raise AssertionError('Startup/queueing attempted physical actuation')
                if predicate():
                    return
            raise AssertionError(description+'; last statuses='+json.dumps(probe.received, ensure_ascii=False))

        try:
            child([sys.executable, '-m', 'louti_bringup.patrol_localization', '--map', str(saved),
                   '--config', str(config), '--initial-pose-mode', 'manual'], 'localizer')
            child([sys.executable, str(ROOT/'visualization/patrol_display.py'), '--map', str(saved)], 'display')
            child([sys.executable, '-m', 'louti_bringup.patrol_mission', '--ros-args',
                   '-p', 'map_dir:='+str(saved), '-p', 'config_file:='+str(config),
                   '-p', 'runtime_dir:='+str(test_root/'missions')], 'mission')
            until(lambda: all(key in probe.received for key in ('display_status', 'localization_status', 'status'))
                  and probe.seed_pub.get_subscription_count() > 0, 15., 'Patrol nodes did not become visible')
            assert not probe.received['localization_status'].get('valid'), 'Localization must wait for explicit seed'
            seed = PoseWithCovarianceStamped()
            seed.header.frame_id, seed.header.stamp = 'louti_selected_floor', browser_stamp()
            seed.pose.pose.orientation.w = 1.
            seed.pose.covariance[0] = seed.pose.covariance[7] = .1**2
            seed.pose.covariance[35] = .1**2
            probe.seed_pub.publish(seed)
            until(lambda: bool(probe.received['display_status'].get('error_detail')), 3.,
                  'An unsynchronized browser click did not produce rejection feedback')
            assert not probe.seeds, 'The first click must not infer a clock offset or become a map seed'
            assert not clock_request('/status')['ready']
            calibrate_browser()
            # Discovery of the UI is not evidence that the separate localizer
            # has received its first body/validity messages. Wait for that
            # explicit status before testing a valid seed (startup rejection
            # is correct when it has not received them yet).
            until(lambda: probe.received['localization_status'].get('waiting_for') == ['initial_pose'],
                  8., 'Live LIO inputs were not ready for the initial-pose transport test')
            seed.header.stamp = browser_stamp()
            probe.seed_pub.publish(seed)
            until(lambda: bool(probe.seeds), 5., 'Floor seed did not reach map coordinates')
            assert probe.seeds[-1].header.frame_id == 'louti_map'
            assert abs(probe.seeds[-1].pose.pose.position.z-.4) < .03
            converted_stamp = probe.seeds[-1].header.stamp
            converted_ns = converted_stamp.sec*1_000_000_000+converted_stamp.nanosec
            assert -.1 <= (probe.get_clock().now().nanoseconds-converted_ns)*1e-9 < 1., \
                'A validated browser click must be forwarded in robot ROS time'
            until(lambda: probe.received['localization_status'].get('seed_status') == 'accepted'
                  and probe.received['localization_status'].get('seed_received_count') == 1, 5.,
                  'The initial pose never received an explicit localizer acknowledgment')
            until(lambda: probe.received.get('localization_status', {}).get('valid')
                  and probe.alignment is not None, 25., 'Explicit seeded localization never became valid')
            assert np.linalg.norm(probe.alignment[:3, 3]-probe.map_world[:3, 3]) < .06
            probe.seed_pub.publish(seed)
            until(lambda: 'Duplicate or out-of-order initial pose' in
                  (probe.received['display_status'].get('error_detail') or ''), 3., 'Repeated seed was not rejected')
            assert len(probe.seeds) == 1
            # Make the stale stamp later than the first floor barrier, so this
            # specifically exercises freshness rather than floor or replay checks.
            until(lambda: probe.get_clock().now().nanoseconds-
                  probe.received['display_status']['selected_since_ns'] > 6_000_000_000,
                  7., 'Initial floor timestamp did not advance in ROS time')
            rejected = PoseStamped()
            rejected.header.frame_id, rejected.header.stamp = 'louti_selected_floor', browser_stamp(5.5)
            rejected.pose.position.x, rejected.pose.position.y, rejected.pose.orientation.w = .45, .45, 1.
            probe.goal_pub.publish(rejected)
            until(lambda: 'Click timestamp is stale or in the future' in
                  (probe.received['display_status'].get('error_detail') or ''), 3., 'Delayed browser click was not rejected')
            assert not probe.goals
            old_stamp = browser_stamp()
            probe.floor_pub.publish(String(data='floor_2'))
            until(lambda: probe.received['display_status']['selected_floor'] == 'floor_2', 5., 'Floor selector did not acknowledge upstairs')
            stale = PoseStamped()
            stale.header.frame_id, stale.header.stamp = 'louti_selected_floor', old_stamp
            stale.pose.position.x, stale.pose.position.y, stale.pose.orientation.w = .45, .45, 1.
            probe.goal_pub.publish(stale)
            until(lambda: 'Floor changed' in (probe.received['display_status'].get('error_detail') or ''),
                  3., 'Old-floor click was not rejected')
            assert not probe.goals, 'A stale floor click entered the mission queue'
            goal = PoseStamped()
            goal.header.frame_id, goal.header.stamp = 'louti_selected_floor', browser_stamp()
            goal.pose.position.x, goal.pose.position.y = .45, .45
            goal.pose.orientation.z, goal.pose.orientation.w = math.sin(.3), math.cos(.3)
            probe.goal_pub.publish(goal)
            until(lambda: len(probe.goals) == 1 and len(probe.received.get('status', {}).get('goals', [])) == 1,
                  5., 'Valid upstairs click did not enter the queue')
            assert probe.goals[0]['map_id'] == archive.map_id
            assert probe.goals[0]['floor_id'] == 'floor_2'
            assert abs(probe.goals[0]['position'][2]-3.4) < .03
            until(lambda: any(a.get('command') == 'goal' and a.get('accepted')
                              and a.get('goal_number') == 1 and a.get('floor_id') == 'floor_2' for a in probe.acks)
                  and '1.' in probe.texts.get('ui_queue', '') and '二楼' in probe.texts.get('ui_queue', '')
                  and any(m.action == Marker.ADD and m.type == Marker.TEXT_VIEW_FACING and m.text == '1'
                          and m.header.frame_id == 'louti_selected_floor' for m in probe.floor_markers),
                  5., 'Accepted goal was not acknowledged and visibly numbered on the selected floor')
            probe.goal_pub.publish(goal)
            until(lambda: 'Duplicate or out-of-order goal' in
                  (probe.received['display_status'].get('error_detail') or ''), 3., 'Repeated goal was not rejected')
            assert len(probe.goals) == 1
            assert len(probe.received['status']['goals']) == 1
            assert not probe.nonzero and not any(probe.arm_requests)
            until(lambda: probe.received.get('localization_status', {}).get('valid'),
                  5., 'Localization did not remain available while queueing')
            probe.inputs_enabled = False
            until(lambda: not probe.received.get('localization_status', {}).get('valid', True),
                  4., 'Localization stayed valid after sensor silence')

            # Restart only the localizer. The stored fixture start is the same
            # physical pose as the live body, expressed in a different full 3-D
            # world frame. No new UI seed, goal, start or resume is published.
            stop_child('localizer')
            seed_count, goal_count = len(probe.seeds), len(probe.goals)
            saved_start = archive.metadata['start_body_pose']
            np.testing.assert_allclose(saved_start['position'], [0., 0., .4])
            np.testing.assert_allclose(saved_start['orientation'], [0., 0., 0., 1.])
            probe.received.pop('localization_status', None)
            probe.alignment = None
            probe.inputs_enabled = True
            child([sys.executable, '-m', 'louti_bringup.patrol_localization', '--map', str(saved),
                   '--config', str(config), '--initial-pose-mode', 'saved-start'], 'localizer_saved_start')
            until(lambda: probe.received.get('localization_status', {}).get('initial_pose_mode') == 'saved-start'
                  and probe.received['localization_status'].get('initial_pose_source') == 'saved_start'
                  and probe.received['localization_status'].get('valid')
                  and probe.alignment is not None, 25.,
                  'Saved-start localization never became valid without a new operator seed')
            automatic = probe.received['localization_status']
            assert automatic.get('seed_status') == 'accepted', automatic
            assert automatic.get('seed_received_count') == 1, automatic
            assert automatic.get('seed_accepted_count') == 1, automatic
            assert automatic.get('confirmations', 0) >= 3, \
                'Saved-start initialization must still pass the normal repeated map matching'
            assert np.linalg.norm(probe.alignment[:3, 3]-probe.map_world[:3, 3]) < .06
            assert np.linalg.norm(probe.alignment[:3, :3]-probe.map_world[:3, :3]) < .06
            assert len(probe.seeds) == seed_count, 'Saved-start startup must not need a new external seed'
            assert len(probe.goals) == goal_count == 1, 'Saved-start startup must not add or replay goals'
            assert not probe.nonzero and not any(probe.arm_requests)
            probe.inputs_enabled = False
            until(lambda: not probe.received.get('localization_status', {}).get('valid', True),
                  4., 'Saved-start mode ignored sensor silence')
            print('PASS: HTTP-calibrated browser clock (+120 s) -> real ROS floor selection -> '
                  'seeded 3-D localization -> acknowledged, visibly numbered upstairs goal; '
                  'uncalibrated/stale/replayed/old-floor clicks and sensor silence rejected; '
                  'saved-start localizer restart passed map matching without a new operator seed; '
                  'no arm request or nonzero velocity.')
        except Exception:
            for path in logs:
                print(f'--- {path.name} ---', file=sys.stderr)
                print(path.read_text(errors='replace')[-8000:], file=sys.stderr)
            raise
        finally:
            for _, process, _ in children:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
            for _, process, stream in children:
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=3.)
                stream.close()
            probe.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
