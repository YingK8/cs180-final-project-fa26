# ROS 2 Jazzy + Gazebo Harmonic + ros2_control + MoveIt 2 + the Annin Robotics AR4 arm.
#
# Base: osrf/ros:jazzy-desktop (Ubuntu 24.04), pinned by digest.
# Gazebo Harmonic comes with ros-jazzy-ros-gz (the recommended pairing for Jazzy).
# The AR4 packages are built from source at a pinned commit of github.com/ycheng517/ar4_ros_driver.
#
# Build with ros/run.sh build (limits the build to 8 CPUs).

ARG BASE=osrf/ros:jazzy-desktop@sha256:2f520187e84304fffb60d19c9a7d8e2e79d563a6e579a090427e5994eb1b8c45
FROM ${BASE}

ARG AR4_REPO=https://github.com/ycheng517/ar4_ros_driver.git
ARG AR4_COMMIT=4b88db1c924515f7ce343105d46a637ecf2d7659
ARG JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    MAKEFLAGS=-j8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ROS 2 / Gazebo / control / MoveIt packages from packages.ros.org (Jazzy sync at build time).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros-gz \
        ros-jazzy-ros-gz-bridge \
        ros-jazzy-ros-gz-sim \
        ros-jazzy-ros-gz-image \
        ros-jazzy-ros-gz-interfaces \
        ros-jazzy-gz-ros2-control \
        ros-jazzy-ros2-control \
        ros-jazzy-ros2-controllers \
        ros-jazzy-gripper-controllers \
        ros-jazzy-joint-trajectory-controller \
        ros-jazzy-joint-state-broadcaster \
        ros-jazzy-moveit \
        ros-jazzy-moveit-planners-ompl \
        ros-jazzy-moveit-simple-controller-manager \
        ros-jazzy-moveit-ros-move-group \
        ros-jazzy-moveit-kinematics \
        ros-jazzy-moveit-msgs \
        ros-jazzy-xacro \
        ros-jazzy-launch-param-builder \
        ros-jazzy-tf2-ros-py \
        ros-jazzy-cv-bridge \
        python3-numpy python3-pil python3-yaml python3-colcon-common-extensions \
        git mesa-utils libegl1 libgl1 libglvnd0 \
    && rm -rf /var/lib/apt/lists/*

# AR4 driver, description, Gazebo and MoveIt packages, pinned.
WORKDIR /opt/ar4_ws
RUN git clone ${AR4_REPO} src/ar4_ros_driver \
    && git -C src/ar4_ros_driver checkout ${AR4_COMMIT} \
    && rm -rf src/ar4_ros_driver/.git \
    && apt-get update \
    && (rosdep update --rosdistro jazzy || rosdep update --rosdistro jazzy) \
    && rosdep install --from-paths src --ignore-src -r -y --rosdistro jazzy \
    && rm -rf /var/lib/apt/lists/*
RUN source /opt/ros/jazzy/setup.bash \
    && colcon build --parallel-workers ${JOBS} --cmake-args -DCMAKE_BUILD_TYPE=Release \
       --packages-up-to annin_ar4_description annin_ar4_driver annin_ar4_gazebo annin_ar4_moveit_config \
    && rm -rf build log

# Record what is in the image.
RUN echo "AR4 ${AR4_REPO} @ ${AR4_COMMIT}" > /opt/stackgen_versions.txt \
    && dpkg-query -W -f='${Package} ${Version}\n' 'ros-jazzy-ros-gz*' 'ros-jazzy-gz-*' 'ros-jazzy-moveit' \
       'ros-jazzy-ros2-control' 'ros-jazzy-ros2-controllers' 'ros-jazzy-gz-ros2-control' 'ros-jazzy-desktop' \
       >> /opt/stackgen_versions.txt \
    && (gz sim --versions >> /opt/stackgen_versions.txt 2>&1 || true)

COPY entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh && mkdir -p /tmp/home && chmod 1777 /tmp/home

ENV HOME=/tmp/home \
    ROS_LOG_DIR=/tmp/home/roslog \
    ROS_DOMAIN_ID=87 \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    GZ_PARTITION=stackgen_ros \
    GZ_IP=127.0.0.1 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp

WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
