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
Controller completion nevertheless checks measured 3D proximity, so matching XY
on a different stair height does not count as endpoint arrival.

## Execution permission and measured waypoint progress

Both planner and controller accept `require_execution_enabled` (default false
for upstream compatibility) and `execution_enabled_timeout_sec` (default 0.5).
The indoor launch enables this requirement and remaps their relative
`execution_enabled` Bool subscription to the actuator gate's `/louti/armed`
heartbeat. Missing, false or stale permission freezes the FSM without consuming
waypoints. The controller continuously publishes zero Twist and frozen=true,
so pre-arm readiness checks do not deadlock while motion remains disabled.
Plans received while disabled are discarded. Every new arming epoch requires a
newly timestamped plan; a delayed pre-arm plan cannot be replayed.

The FSM uses fresh measured 3D odometry within `fsm.waypoint_tolerance` (default
0.12 m) to advance or finish preset waypoints. Nominal spline duration no longer
proves arrival: expiration replans the same taught coordinate from measured
pose. Disarm preserves the current waypoint; rearm discards the old local path
and replans from the latest pose. An occupied taught target is retained rather
than silently replaced by a nearby point. Final measured arrival publishes an
explicit stationary hold trajectory before route completion. `fsm.odom_timeout_sec`
(default 0.3 s) guards both source timestamp and monotonic receipt age.

The manager's formerly hardcoded 0.2 m minimum planning distance is now
`manager.min_plan_distance` (default 0.02 m), validated to be below the preset
waypoint arrival tolerance. This avoids a dead zone between the tighter arrival
tolerance and the old minimum planning distance. The indoor controller uses a
smaller endpoint tolerance than the FSM.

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
`test/test_gate_route.py` additionally exercises the actual gated FSM and
controller with a synthetic, initially empty occupancy map. It checks disabled
waiting, stationary robot behavior across trajectory durations, 3D arrival,
disarm/rearm, heartbeat loss, explicit final hold, and visualization frame
consistency. No robot or real terrain is represented in this regression.

ROS execution/build results must be reported separately from this test's
existence; creating a test is not evidence that the robot has been validated.
