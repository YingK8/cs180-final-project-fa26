#!/bin/bash
# Source ROS 2 Jazzy and the AR4 workspace, then run the command.
set -e
source /opt/ros/jazzy/setup.bash
source /opt/ar4_ws/install/setup.bash
# exported models (data/stackgen/ros/models) and the AR4 meshes
export GZ_SIM_RESOURCE_PATH="${STACKGEN_ROS_OUT:-/ws/out}/models:/opt/ar4_ws/install/annin_ar4_description/share:${GZ_SIM_RESOURCE_PATH}"
mkdir -p "$HOME" "$ROS_LOG_DIR" 2>/dev/null || true
exec "$@"
