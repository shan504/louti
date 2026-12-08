# SCAN-Planner indoor adaptation patches

Upstream: `wuyi2121/SCAN-Planner`, `ros2-community` commit
`d0b921c9b05a6d291d144d60882b2e0e88d2c0e0`. Changes below are local to
`shan504/louti`; no farm source was changed.

## Controller input and execution validity

`closed_loop_controller.cpp` now checks both monotonic receive age and ROS header
age for odometry. Non-finite positions, invalid quaternions, stale/future stamps,
and a configured frame mismatch stop tracking. Duplicate and out-of-order
odometry cannot refresh the watchdog. Cubic spline points, knot count, strictly
increasing finite knots, duration, derivatives and start time are validated
before constructing/evaluating the trajectory. Stale, duplicated or reordered
splines are rejected and stop the controller.

| Parameter | Default | Contract |
| --- | ---: | --- |
| `odom_timeout_sec` | 0.30 | Maximum odometry receipt age and source timestamp age |
| `trajectory_start_timeout_sec` | 0.50 | Maximum plan timestamp age on receipt |
| `trajectory_timeout_sec` | 30.0 | Hard maximum wall-clock lifetime of one spline |
| `trajectory_grace_sec` | 3.0 | Extra wall-clock time beyond spline duration |
| `future_stamp_tolerance_sec` | 0.10 | Permitted small source clock lead |
| `max_control_gap_sec` | 0.25 | Maximum ROS or monotonic gap between active control ticks |
| `expected_odom_frame` | empty | If set, reject odometry in a different frame |

Trajectory expiry uses the smaller of the hard cap and spline duration plus
grace, including heading-alignment pauses. A fault emits zero velocity and
discards the active spline. Fresh odometry alone cannot restart the discarded
trajectory; a newly timestamped valid spline is required. These are controller
input checks, not a replacement for the separate operator-armed actuator gate.
If simulation time or localization epoch resets, restart the controller; old
accepted timestamps intentionally remain a replay barrier.

Valid replanning still replaces the active spline. Completion now drops the
active spline instead of continuing to correct endpoint error indefinitely.
The controller tracks XY and yaw; it does not implement a stair-climbing gait.

## Extrinsic parameters

`grid_map.cpp` replaces hardcoded transforms with:

- `grid_map.lidar_extrinsic`: 16 row-major doubles;
- `grid_map.depth_extrinsic`: 16 row-major doubles.

Each is `T_pose_sensor`: raw sensor coordinates into the coordinate frame whose
pose arrives on `sensor_pose`. Values must form a finite rigid 4x4 homogeneous
transform, with an orthonormal proper rotation and bottom row `[0, 0, 0, 1]`.
The original defaults remain for upstream simulation compatibility. They are
**not** a calibration for this user's Go2. The indoor pipeline instead supplies
world-frame points and the actual LiDAR pose with `cloud_is_world=true` and
`need_extrinsic=false`, and performs the calibrated body conversion separately.
Map resolution and size must be finite and positive; an unknown sensor type
fails startup instead of silently selecting another sensor.

## Limits that remain

The upstream inflated-occupancy query treats unknown uninflated voxels as free.
The map does not establish that every planned foot placement has supporting
terrain, nor does it independently guarantee detection of a stair edge or
negative obstacle. This patch does not change that planning model. Use a
verified route and supervised hardware validation; do not claim arbitrary
unexplored stair traversal or drop-off safety from collision-free occupancy.

## Validation

`test/test_controller_watchdog.py` launches the actual controller on isolated
`/controller_watchdog_test/*` topics. It checks valid motion, odometry dropout,
no restart from odometry alone, finite trajectory lifetime, malformed knots,
NaN values and stale/reordered trajectory rejection. It does not load a Unitree
bridge. It is registered as a `launch_testing` test in the package CMake file.
ROS execution/build results must be reported separately from this test's
existence; creating a test is not evidence that the robot has been validated.
