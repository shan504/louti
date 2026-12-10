"""Display-only measured-point storage; never adjusts a pose or point position."""
from collections import deque
import numpy as np


def decode_cloud(msg):
    """Read organized/padded ROS PointCloud2 xyz, optional intensity."""
    fields = {f.name: f for f in msg.fields}
    names, formats, offsets = [], [], []
    endian = '>' if msg.is_bigendian else '<'
    for name in ('x', 'y', 'z', 'intensity'):
        f = fields.get(name)
        if f is None and name == 'intensity':
            continue
        if f is None or f.count != 1 or f.datatype not in (7, 8):
            raise ValueError(f'Expected floating-point {name}')
        size = 4 if f.datatype == 7 else 8
        if f.offset < 0 or f.offset + size > msg.point_step:
            raise ValueError('Point field exceeds point_step')
        names.append(name)
        formats.append(endian + ('f4' if size == 4 else 'f8'))
        offsets.append(f.offset)
    if msg.width * msg.height == 0:
        return np.empty((0, 4), dtype=np.float32)
    if msg.row_step < msg.width * msg.point_step:
        raise ValueError('Invalid row_step')
    size = (msg.height - 1) * msg.row_step + msg.width * msg.point_step
    if len(msg.data) < size:
        raise ValueError('Truncated point cloud')
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                     'itemsize': msg.point_step})
    raw = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                     strides=(msg.row_step, msg.point_step))
    points = np.zeros((msg.height * msg.width, 4), dtype=np.float32)
    for i, name in enumerate(('x', 'y', 'z', 'intensity')):
        if name in names:
            points[:, i] = raw[name].reshape(-1)
    points[:, 3] = np.nan_to_num(points[:, 3])
    return points[np.isfinite(points[:, :3]).all(axis=1)]


class RollingCloud:
    def __init__(self, seconds=3., max_points=200000):
        if not 0 < seconds <= 10 or not 1 <= max_points <= 1000000:
            raise ValueError('Display window must be bounded')
        self.seconds, self.max_points = seconds, max_points
        self.chunks = deque()
        self.count = 0

    def clear(self):
        self.chunks.clear()
        self.count = 0

    def expire(self, now):
        while self.chunks and now - self.chunks[0][0] > self.seconds:
            self.count -= len(self.chunks.popleft()[1])

    def add(self, points, now):
        self.expire(now)
        points = np.asarray(points[-self.max_points:], dtype=np.float32).copy()
        if len(points):
            self.chunks.append((now, points))
            self.count += len(points)
        while self.count > self.max_points:
            age, oldest = self.chunks.popleft()
            excess = self.count - self.max_points
            if len(oldest) > excess:
                self.chunks.appendleft((age, oldest[excess:].copy()))
                self.count -= excess
            else:
                self.count -= len(oldest)

    def snapshot(self, now):
        self.expire(now)
        return (np.concatenate([p for _, p in self.chunks]) if self.chunks
                else np.empty((0, 4), dtype=np.float32))


def read_mesh(path):
    with np.load(path, allow_pickle=False) as data:
        triangles, indices, palette = data['triangles'], data['colors'], data['palette']
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles)
            or not np.isfinite(triangles).all() or indices.shape != (len(triangles),)
            or indices.dtype.kind not in 'iu' or palette.ndim != 2 or palette.shape[1] != 4
            or not np.isfinite(palette).all() or np.any(palette < 0) or np.any(palette > 1)
            or np.any(indices < 0) or np.any(indices >= len(palette))):
        raise ValueError('Invalid fixed standing mesh')
    return triangles.reshape(-1, 3), palette[np.repeat(indices, 3)]
