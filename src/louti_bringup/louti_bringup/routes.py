"""Same-session routes; recorded xyz are BODY positions, not floor heights."""
import argparse
import json
import math
from pathlib import Path
import select
import sys
import time
import numpy as np
import yaml
from .geometry import vector, nearest_distance


def load_route(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or data.get('schema') != 1 or data.get('frame') != 'louti_world':
        raise ValueError('Unsupported route/frame')
    if not isinstance(data.get('session_id'), str) or not data['session_id']:
        raise ValueError('Route lacks its original mapping session')
    points = data.get('body_waypoints', [])
    if not isinstance(points, list) or not 2 <= len(points) <= 1000:
        raise ValueError('Route needs 2..1000 body waypoints')
    points = np.array([vector(p, 3) for p in points])
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(distances < .03) or np.any(distances > 1.5):
        raise ValueError('Adjacent waypoints must be 0.03..1.5 m apart; record closely on stairs')
    if np.any(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1) < .03):
        raise ValueError('A route segment must have horizontal travel; do not record vertical body bobbing')
    data['body_waypoints'] = points.tolist()
    return data


def at_route_start(position, yaw, points, tolerance):
    delta=np.asarray(points[1],dtype=float)-np.asarray(points[0],dtype=float)
    heading=math.atan2(delta[1],delta[0])
    error=math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
    return np.linalg.norm(np.asarray(position)-np.asarray(points[0])) <= tolerance and abs(error) <= .5


def save_route(path, session, points):
    path = Path(path)
    # Never silently overwrite a surveyed route.
    data = dict(schema=1, frame='louti_world', session_id=session,
                body_waypoints=[list(map(float,p)) for p in points])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(data, stream, sort_keys=False)


def record_main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, String
    parser = argparse.ArgumentParser(description='Enter records body xyz; u undo; q saves. Keep mapping running.')
    parser.add_argument('--output', required=True)
    opts, ros_args = parser.parse_known_args(args)
    if Path(opts.output).exists():
        parser.error('Route already exists; choose a new name')
    rclpy.init(args=ros_args)
    node = Node('louti_route_recorder')
    state = dict(session=None, pose=None, rx=0., valid=False, valid_rx=0., armed=False, armed_rx=0.)
    points = []
    def session(msg):
        if state['session'] and state['session'] != msg.data:
            raise RuntimeError('Mapping session changed while recording')
        state['session'] = msg.data
    def odom(msg):
        if msg.header.frame_id != 'louti_world':
            return
        p = msg.pose.pose.position
        state.update(pose=[p.x,p.y,p.z], rx=time.monotonic())
    def validity(msg):
        state.update(valid=msg.data, valid_rx=time.monotonic())
    def armed(msg):
        state.update(armed=msg.data, armed_rx=time.monotonic())
    node.create_subscription(String, '/louti/session_id', session, QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Odometry, '/louti/body_odom', odom, qos_profile_sensor_data)
    node.create_subscription(Bool, '/louti/localization_valid', validity, 10)
    node.create_subscription(Bool, '/louti/armed', armed, 10)
    print('Use the Go2 remote for teaching. Enter: record; u: undo; q: save. Motor gate must be DISARMED.', flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            raw = sys.stdin.readline()
            if raw == '':
                raise RuntimeError('Interactive stdin closed; route was not saved')
            command = raw.strip().lower()
            if command == 'u':
                if points: points.pop()
                print(f'{len(points)} points', flush=True)
                continue
            if command == 'q':
                if len(points) < 2:
                    print('Need at least 2 points.', flush=True)
                    continue
                save_route(opts.output, state['session'], points)
                print(f'Saved {opts.output}; keep this mapping session alive.', flush=True)
                break
            if command:
                print('Use Enter, u or q.', flush=True)
                continue
            now = time.monotonic()
            if state['armed'] or now-state['armed_rx'] > .5:
                print('Gate is armed or its status is unavailable; disarm first.', flush=True)
                continue
            if not state['session'] or not state['valid'] or now-state['valid_rx'] > .5 or now-state['rx'] > .3:
                print('Waiting for fresh valid localization.', flush=True)
                continue
            p = vector(state['pose'], 3)
            if points and (not .03 <= np.linalg.norm(p-np.array(points[-1])) <= 1.5 or
                           np.linalg.norm(p[:2]-np.array(points[-1])[:2]) < .03):
                print('Distance must be 0.03..1.5 m with horizontal travel; on stairs use 0.3..0.5 m.', flush=True)
                continue
            points.append(p.tolist())
            print(f'{len(points)}: {np.round(p,3).tolist()}', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def guard_main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool, String
    rclpy.init(args=args)
    class Guard(Node):
        def __init__(self):
            super().__init__('louti_route_guard')
            self.route = load_route(self.declare_parameter('route_file','').value)
            self.radius = self.declare_parameter('corridor_radius_m', .20).value
            self.start_radius = self.declare_parameter('start_tolerance_m', .30).value
            if not 0.05 <= self.radius <= .40 or not .05 <= self.start_radius <= .5:
                raise ValueError('Invalid route guard tolerances')
            self.session = None
            self.pose = None
            self.rx = 0.
            self.cmd = None
            self.cmd_rx = 0.
            self.entered = False
            self.fault = None
            self.pub = self.create_publisher(Bool, '/louti/route_valid', 10)
            self.status = self.create_publisher(String, '/louti/route_status', 10)
            self.create_subscription(String,'/louti/session_id', self.on_session, QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(Odometry,'/louti/body_odom',self.odom,qos_profile_sensor_data)
            self.create_subscription(Twist,'/louti/cmd_vel',self.velocity,10)
            self.create_timer(.05,self.tick)
        def on_session(self,msg):
            self.session=msg.data
            if self.session != self.route['session_id']:
                self.fault='Route belongs to another mapping session; record again'
        def odom(self,msg):
            if msg.header.frame_id != 'louti_world': return
            p,q=msg.pose.pose.position,msg.pose.pose.orientation
            self.pose=([p.x,p.y,p.z],math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            self.rx=time.monotonic()
        def velocity(self,msg):
            self.cmd=(msg.linear.x,msg.linear.y)
            self.cmd_rx=time.monotonic()
        def tick(self):
            valid=False
            reason=self.fault or 'Move to this session route start and face the first segment (within 0.5 rad)'
            if not self.fault and self.pose and self.session == self.route['session_id'] and time.monotonic()-self.rx < .3:
                p,yaw=self.pose
                points=self.route['body_waypoints']
                if not self.entered:
                    self.entered=at_route_start(p,yaw,points,self.start_radius)
                if self.entered:
                    valid=nearest_distance(p,points)<=self.radius
                    reason='ready' if valid else 'Body left recorded route corridor'
                    if valid and self.cmd and time.monotonic()-self.cmd_rx < .3:
                        vx,vy=self.cmd
                        prediction=np.array(p)+.8*np.array([math.cos(yaw)*vx-math.sin(yaw)*vy, math.sin(yaw)*vx+math.cos(yaw)*vy,0.])
                        valid=np.isfinite(prediction).all() and nearest_distance(prediction,points)<=self.radius
                        if not valid: reason='Command predicts leaving recorded route corridor'
            self.pub.publish(Bool(data=bool(valid)))
            self.status.publish(String(data=reason))
    node=Guard()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok(): node.pub.publish(Bool(data=False))
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
