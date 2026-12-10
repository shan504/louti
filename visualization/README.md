# Indoor diagnostic display

Run `bash scripts/foxglove.sh restart` after updating this repository, then connect
Foxglove to `ws://GO2_IP:8766` and import `visualization/foxglove.json`. Only the
separate, labeled `louti-foxglove` container is replaced. The indoor mapping
container and all farm containers remain untouched; the existing Foxglove image
is reused. The configuration, display code and mesh are mounted read-only.

The camera is fixed in `louti_world`; it does not follow the robot. The Go2 mesh
has a **fixed standing joint pose**, not live joint telemetry. Its full body pose
uses the raw LIO IMU pose, the actual imported body-from-LiDAR calibration and
the same LiDAR-to-IMU extrinsics as bringup. It is never flattened onto the floor.
A red translucent mesh and an invalid label mean localization health is false or
stale. When raw odometry stops, the last pose is explicitly labeled stale. This
display remains diagnostic even when localization reports valid and cannot arm
or move the robot.

`/louti/visualization/dense_cloud` retains unmodified measured world points for at
most 3 seconds and 200,000 points, publishing at 1 Hz. Old points are removed;
there is no pose smoothing, coordinate correction, averaging, or change to LIO
thresholds. Repeated surfaces from a jumping LIO pose remain visible. Model
updates are limited to 2 Hz. The original single-frame cloud is available in the
3D topic list but hidden by default to avoid duplicate rendering and bandwidth.
This short rolling display is not a saved map or a localization fix.

The sidecar publishes only `/louti/visualization/*`. Foxglove exposes read-only
topics and connection graph; it enables no publishing, parameter editing or
service calls. Asset provenance and licenses are under `assets/go2/`.
