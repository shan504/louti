# Source provenance and independent project boundary

SCAN-Planner core copied from https://github.com/wuyi2121/SCAN-Planner,
branch `ros2-community`, commit `d0b921c9b05a6d291d144d60882b2e0e88d2c0e0`.
Authors: Han Zheng, Zhe Chen, Yiwen Fu, Ming Yang, Tong Qin.
The community ROS2 port is distinct from the original paper's verified system.
The original Apache-2.0 LICENSE and NOTICE remain at the repository root.
The original README is retained in `docs/SCAN_UPSTREAM_README.md`.

This hardware distribution retains `src/planner`; the optional visual simulator,
meshes and simulator-only runtime dependencies are omitted. Use this project's
launch files, not the upstream all-in-one simulator launch.

Modifications include guarded controller/extrinsic validation (docs/SCAN_PATCHES.md),
the independent `louti_bringup` package, local configuration import, isolated
container/CLI, same-session route handling and validation. New integration code
is Apache-2.0 unless an individual file says otherwise.

External dependencies are downloaded by exact commit from
`docker/dependencies.lock.json`; their original licenses remain with their source.
FAST-LIO is GPL-2.0, Livox driver/SDK2 are MIT, Unitree ROS2 messages are BSD-3-Clause.
These components are not relicensed by the root Apache-2.0 license. Local FAST-LIO
patches are applied reproducibly by `scripts/fetch_dependencies.py`; source and
patch content are available to anyone building the image. See docs/LIO_NOTES.md.

Elevator-LIO is fetched from https://github.com/xiaofan4122/Elevator-LIO at
`48687967aaf20d5fa5f66195dd4e4e9b85849bc1` using `docker/elevator.lock.json`.
Its GPL-2.0-or-later license remains with the fetched source; independently
licensed upstream components retain their own notices. The two published patches
only add a headless build option, configurable output frames and a source-timed
registered cloud consistent with the odometry. They do not change the estimator.
Derived YAML templates carry source URLs, hashes and the upstream license.

Farm deployment `shan504/liosam`, branch `noetic-mid360s-detail`, commit
`3e983595610eb91096babf836774110aa48463ff`, was read only. Minimal independent
copies now live in `vendor/farm_noetic`, with per-file source/copy hashes and
changes in `SOURCE_MANIFEST.json`. Elevator display reuses its measured-point
retention algorithm. The optional Noetic comparison launcher reads installed
workspaces/binaries and copies actual configuration; it never runs the farm's
startup/navigation scripts or writes to the farm checkout, ROS master or maps.

Project established 2026-12-08. No real calibration, robot address or surveyed
route is committed; examples are explicitly marked and do not enable motion.
