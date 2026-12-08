# Hardware runtime, independent from the farm image and host ROS installations.
# ROS Humble's Jammy image supports both linux/amd64 and linux/arm64.
FROM ros:humble-ros-base-jammy

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ARG BUILD_JOBS=2
ARG BUILD_TESTING=OFF

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates pkg-config util-linux \
    python3-dev python3-colcon-common-extensions python3-yaml python3-numpy \
    python3-matplotlib python3-pytest \
    libeigen3-dev libpcl-dev libarmadillo-dev libapr1-dev \
    ros-humble-ament-cmake-auto ros-humble-rosidl-default-generators \
    ros-humble-rosidl-generator-dds-idl \
    ros-humble-rclcpp-components \
    ros-humble-ament-cmake-gtest ros-humble-launch-testing-ament-cmake \
    ros-humble-ament-lint-auto ros-humble-ament-lint-common \
    ros-humble-cv-bridge ros-humble-pcl-conversions ros-humble-pcl-ros \
    ros-humble-tf2-geometry-msgs ros-humble-tf2-eigen ros-humble-tf2-ros \
    ros-humble-rmw-cyclonedds-cpp ros-humble-rmw-fastrtps-cpp ros-humble-sensor-msgs \
    ros-humble-geometry-msgs ros-humble-nav-msgs ros-humble-std-srvs \
    ros-humble-message-filters ros-humble-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/louti
COPY docker/dependencies.lock.json /opt/louti/docker/dependencies.lock.json
COPY scripts/fetch_dependencies.py /opt/louti/scripts/fetch_dependencies.py
RUN python3 scripts/fetch_dependencies.py --dest /opt/louti_deps
RUN cmake -S /opt/louti_deps/sdk/Livox-SDK2 -B /opt/louti_deps/sdk-build \
      -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/louti_deps/sdk-build --parallel "${BUILD_JOBS}" \
    && cmake --install /opt/louti_deps/sdk-build \
    && ldconfig

COPY src /opt/louti/src
# Explicit package selection excludes Gazebo and the optional visual simulator.
# No farm workspace, image, driver installation or shell profile is sourced.
RUN source /opt/ros/humble/setup.bash \
    && CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}" colcon build \
      --base-paths /opt/louti_deps/src /opt/louti/src \
      --executor sequential \
      --packages-select scan_planner_msgs plan_env path_searching bspline_opt \
        traj_utils scan_planner louti_bringup fast_lio livox_ros_driver2 unitree_api \
      --cmake-args -DROS_EDITION=ROS2 -DDISTRO_ROS=humble \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING="${BUILD_TESTING}"

COPY tests /opt/louti/tests
COPY docker/entrypoint.sh /usr/local/bin/louti-entrypoint
RUN chmod 0755 /usr/local/bin/louti-entrypoint
ENV PYTHONUNBUFFERED=1 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    ROS_DOMAIN_ID=0 \
    HOME=/runtime/home \
    ROS_HOME=/runtime/ros \
    ROS_LOG_DIR=/runtime/logs/ros
WORKDIR /runtime
ENTRYPOINT ["/usr/local/bin/louti-entrypoint"]
CMD ["bash"]
