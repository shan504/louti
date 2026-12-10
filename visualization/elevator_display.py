#!/usr/bin/env python3
"""ROS2 Elevator-LIO display using the vendored farm's measured-point policy.

This display stores registered world returns only. It has no pose graph, pose
correction, terrain flattening, persistent archive, or robot control interface.
"""
import numpy as np

from vendor.farm_noetic.dense_map import AnchoredDisplay


class ElevatorDenseCloud:
    """Bounded all-route world cloud, compatible with IndoorDisplay's store."""

    def __init__(self, voxel=.015, max_points=450000, fine_voxel=.0075):
        if (not np.isfinite(voxel) or voxel <= 0 or
                not isinstance(max_points, int) or isinstance(max_points, bool) or
                not 1 <= max_points <= 450000 or fine_voxel != voxel / 2):
            raise ValueError('Expected bounded dense-map budget and half-size fine voxels')
        self.voxel, self.max_points, self.fine_voxel = voxel, max_points, fine_voxel
        self.clear()

    def clear(self):
        self.display = AnchoredDisplay(self.voxel, self.max_points, self.fine_voxel)

    @property
    def count(self):
        store = self.display if self.display.fine is None else self.display.fine
        return len(store.points)

    def add(self, points, _received):
        # Points are already in louti_world. Keep the measured XYZ/intensity
        # winners; never call add_scan(), transform(), or pose-graph replay.
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
            raise ValueError('Expected finite measured world XYZI points')
        self.display.add(points)

    def snapshot(self, _now):
        # No rolling expiry: deterministic voxel/hash retention spans the route.
        return self.display.display_points()


def create_display_node(*, patrol=False, live_cloud=True):
    from indoor_display import IndoorDisplay

    return IndoorDisplay(
        node_name='louti_elevator_display', clouds=ElevatorDenseCloud() if live_cloud else None,
        live_cloud=live_cloud,
        ground_state_dir='/display-state',
        require_map_localization=patrol,
        input_decode_hz=10., cloud_publish_sec=3.5,
        cloud_status={
            'backend': 'elevator_lio', 'window_seconds': None,
            'retention': 'all-route measured voxel winners with bounded hash sampling',
            'max_points': 450000, 'voxel_m': .015, 'fine_voxel_initial_m': .0075,
            'fine_voxel_fallback': 'baseline voxels after detail budget is exhausted',
            'pose_graph_reprojection': False, 'terrain_flattening': False,
        })


def main():
    import argparse
    import rclpy
    parser = argparse.ArgumentParser()
    parser.add_argument('--patrol', action='store_true')
    parser.add_argument('--no-live-cloud', action='store_true',
                        help='Show the Go2 model and TF only; do not subscribe to or accumulate live point clouds')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = create_display_node(patrol=args.patrol, live_cloud=not args.no_live_cloud)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
