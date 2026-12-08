#!/usr/bin/env bash
set -eo pipefail
# ROS-generated setup files do not guarantee compatibility with nounset.
source /opt/ros/humble/setup.bash
source /opt/louti/install/setup.bash
exec "$@"
