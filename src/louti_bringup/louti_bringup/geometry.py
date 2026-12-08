"""Explicit frame algebra, independently testable without ROS."""
import json
import math
from pathlib import Path
import numpy as np


def vector(values, n):
    out = np.asarray(values, dtype=float)
    if out.shape != (n,) or not np.isfinite(out).all():
        raise ValueError(f'Expected {n} finite numbers')
    return out


def quaternion_matrix(xyzw):
    q = vector(xyzw, 4)
    norm = np.linalg.norm(q)
    if abs(norm - 1.) > .01:
        raise ValueError('Quaternion must be normalized')
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def matrix_quaternion(r):
    # Eigenvector method is stable near 180 degrees; output order x,y,z,w.
    r = np.asarray(r, dtype=float)
    k = np.array([
        [r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
        [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
        [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
        [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], r.trace()],
    ]) / 3.
    _, eig = np.linalg.eigh(k)
    q = eig[:, -1]
    return q if q[3] >= 0 else -q


def transform(xyz, xyzw):
    t = np.eye(4)
    t[:3,:3] = quaternion_matrix(xyzw)
    t[:3,3] = vector(xyz, 3)
    return t


def load_mount(path):
    data = json.loads(Path(path).read_text())
    if 'transform' in data:
        parent, child = data['header']['frame_id'], data['child_frame_id']
        xyz = [data['transform']['translation'][k] for k in 'xyz']
        xyzw = [data['transform']['rotation'][k] for k in 'xyzw']
    else:
        parent, child = data['parent'], data['child']
        xyz, xyzw = data['xyz'], data['xyzw']
    if parent.lstrip('/') != 'base_link' or child.lstrip('/') in ('', 'base_link', 'map', 'odom'):
        raise ValueError('Calibration must be base_link <- physical LiDAR')
    if np.linalg.norm(vector(xyz, 3)) > 1.:
        raise ValueError('Mount translation exceeds 1 metre; check units')
    return transform(xyz, xyzw)


def imu_from_lidar(translation, rotation):
    t = np.eye(4)
    t[:3,3] = vector(translation, 3)
    r = vector(rotation, 9).reshape(3,3)
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not math.isclose(np.linalg.det(r), 1., abs_tol=1e-5):
        raise ValueError('LiDAR to IMU rotation is not rigid')
    t[:3,:3] = r
    return t


def body_pose(world_from_imu, body_from_lidar, imu_from_lidar_t):
    return world_from_imu @ imu_from_lidar_t @ np.linalg.inv(body_from_lidar)


def nearest_distance(point, waypoints):
    point, points = vector(point, 3), np.asarray(waypoints, dtype=float)
    a, b = points[:-1], points[1:]
    ab = b - a
    denom = np.sum(ab*ab, axis=1)
    ratio = np.clip(np.sum((point-a)*ab, axis=1) / np.maximum(denom, 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(point-(a+ratio[:,None]*ab), axis=1)))
