#!/usr/bin/env python3
"""ROS1 indoor display for the proven LIO-SAM chain; no control outputs."""
import copy
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/louti_bringup'))
sys.path.insert(0, str(ROOT / 'visualization'))
from louti_bringup.geometry import load_mount, matrix_quaternion, transform
from display_core import read_mesh

PREFIX = '/louti/visualization/'
MODEL_FRAME = 'louti_visual_body'


def lidar_to_body(xyz, xyzw, body_from_lidar):
    """LIO-SAM reports LiDAR pose; preserve its full height, pitch and roll."""
    return transform(xyz, xyzw) @ np.linalg.inv(body_from_lidar)


def main():
    if os.environ.get('ROS_MASTER_URI') != 'http://127.0.0.1:11331':
        raise SystemExit('Start through stairs_mapping.sh (isolated indoor ROS master 11331)')
    import rospy
    from geometry_msgs.msg import Point, TransformStamped
    from nav_msgs.msg import Odometry
    from std_msgs.msg import ColorRGBA, String
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker

    rospy.init_node('louti_stairs_display')
    mount = load_mount(os.environ['GO2_BODY_FROM_LIDAR'])
    vertices, colors = read_mesh(ROOT / 'visualization/assets/go2/standing.npz')
    model_pub = rospy.Publisher(PREFIX + 'go2_model', Marker, queue_size=1, latch=True)
    tf_pub = rospy.Publisher('/tf', TFMessage, queue_size=1)
    static_pub = rospy.Publisher('/tf_static', TFMessage, queue_size=1, latch=True)
    label_pub = rospy.Publisher(PREFIX + 'label', Marker, queue_size=1)
    status_pub = rospy.Publisher(PREFIX + 'status', String, queue_size=1, latch=True)
    model = Marker()
    model.header.frame_id = MODEL_FRAME
    model.ns, model.id, model.type = 'go2_fixed_standing', 0, Marker.TRIANGLE_LIST
    model.action, model.frame_locked = Marker.ADD, True
    model.pose.orientation.w = 1.
    model.scale.x = model.scale.y = model.scale.z = 1.
    model.color = ColorRGBA(1., 1., 1., 1.)
    model.points = [Point(*map(float, v)) for v in vertices]
    model.colors = [ColorRGBA(*map(float, c)) for c in colors]
    # Latched once, rather than transmitting/serializing 32k vertices at odom Hz.
    model_pub.publish(model)
    lock = threading.Lock()
    latest = [None]
    world = [None]

    def receive(msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            matrix = lidar_to_body([p.x, p.y, p.z], [q.x, q.y, q.z, q.w], mount)
            frame = msg.header.frame_id.lstrip('/')
            if not frame or frame in (MODEL_FRAME, 'louti_world'):
                raise ValueError('Unexpected LIO-SAM world frame: ' + repr(frame))
            if msg.header.stamp.to_sec() <= 0:
                raise ValueError('LIO-SAM odometry has no source timestamp')
            with lock:
                if world[0] is not None and world[0] != frame:
                    raise ValueError('LIO-SAM world frame changed within this session')
                world[0] = frame
                latest[0] = (matrix, copy.deepcopy(msg.header), time.monotonic())
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            rospy.logerr_throttle(5., str(exc))

    subscriber = rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, receive,
                                  queue_size=1, tcp_nodelay=True)
    alias_sent = False
    rate = rospy.Rate(2)
    rospy.loginfo('Indoor display: full 6D body pose, cached standing Go2 mesh, no movement commands')
    while not rospy.is_shutdown():
        with lock:
            sample = latest[0]
        now = rospy.Time.now()
        state = {'backend': 'proven_go2_lio_sam', 'display_only': True,
                 'navigation_enabled': False, 'model': 'fixed standing; no joint telemetry',
                 'odom_received': sample is not None}
        if sample is not None:
            matrix, header, received = sample
            # Add an identity display alias underneath the actual LIO frame;
            # do not replace an existing TF parent or rewrite a cloud timestamp.
            if not alias_sent:
                alias = TransformStamped()
                alias.header.frame_id, alias.child_frame_id = header.frame_id.lstrip('/'), 'louti_world'
                alias.header.stamp = header.stamp
                alias.transform.rotation.w = 1.
                static_pub.publish(TFMessage([alias]))
                alias_sent = True
            body = TransformStamped()
            body.header = header
            body.header.frame_id = header.frame_id.lstrip('/')
            body.child_frame_id = MODEL_FRAME
            body.transform.translation.x, body.transform.translation.y, body.transform.translation.z = map(float, matrix[:3, 3])
            quat = matrix_quaternion(matrix[:3, :3])
            body.transform.rotation.x, body.transform.rotation.y, body.transform.rotation.z, body.transform.rotation.w = map(float, quat)
            tf_pub.publish(TFMessage([body]))
            age = (now - header.stamp).to_sec()
            # Display status only: this threshold never authorizes locomotion.
            fresh = time.monotonic() - received < 2. and -.1 <= age < 2.
            label = Marker()
            label.header = header
            label.ns, label.id, label.type = 'stairs_mapping_status', 0, Marker.TEXT_VIEW_FACING
            label.action, label.scale.z = Marker.ADD, .12
            label.pose.orientation.w = 1.
            label.pose.position.x, label.pose.position.y, label.pose.position.z = map(float, matrix[:3, 3])
            label.pose.position.z += .65
            label.color = ColorRGBA(.2 if fresh else 1., .85 if fresh else .15, .2, 1.)
            label.text = '3D MAPPING / TELEOP' if fresh else 'WAITING FOR FRESH MAPPING POSE'
            label.lifetime = rospy.Duration(2.)
            label_pub.publish(label)
            state.update(odom_age_seconds=age, odom_fresh=fresh,
                         source_frame=header.frame_id, display_frame='louti_world')
        status_pub.publish(String(json.dumps(state, allow_nan=False)))
        rate.sleep()


if __name__ == '__main__':
    main()
