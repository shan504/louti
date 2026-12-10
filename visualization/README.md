# Indoor diagnostic display

Run `bash scripts/foxglove.sh restart` after updating this repository, then connect
Foxglove to `ws://GO2_IP:8766` and keep the existing Go2 panel; select the indoor visualization topics. Only the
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
most 3 seconds and 100,000 points, publishing at 1 Hz. Old points are removed;
there is no pose smoothing, coordinate correction, averaging, or change to LIO
thresholds. Repeated surfaces from a jumping LIO pose remain visible. Point-cloud decoding uses only the newest packet at up to 5 Hz. The standing
mesh is serialized once and republished only on health/subscriber changes or
a 30-second refresh; its separate display TF updates at 2 Hz. Display processes
run at a lower CPU priority with numerical worker threads limited to one. The original single-frame cloud is available in the
3D topic list but hidden by default to avoid duplicate rendering and bandwidth.
This short rolling display is not a saved map or a localization fix.

The sidecar publishes only `/louti/visualization/*`. Foxglove exposes read-only
topics and connection graph; it enables no publishing, parameter editing or
service calls. Asset provenance and licenses are under `assets/go2/`.
