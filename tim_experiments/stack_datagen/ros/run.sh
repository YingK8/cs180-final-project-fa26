#!/usr/bin/env bash
# ROS 2 Jazzy + Gazebo Harmonic for stackgen, in Docker. See ROS.md.
#
#   ros/run.sh build            build the image stackgen-ros:jazzy (8 CPUs)
#   ros/run.sh up               start the container (idle) in the background
#   ros/run.sh shell [CMD...]   a shell (or CMD) in the running container; starts it if needed
#   ros/run.sh gui [WORLD]      Gazebo with its GUI on this desktop (default: the table world of check d)
#   ros/run.sh gui --arm [WORLD]  the same with the AR4, its controllers, MoveIt and RViz
#   ros/run.sh test [a b ...]   export the test worlds on the host, run the checks in the container
#   ros/run.sh down             stop and remove this project's container(s) and network (nothing else)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"                       # tim_experiments/stack_datagen
export REPO="$(cd "$PKG/../.." && pwd)"
export UID GID="$(id -g)"
OUT="$REPO/data/stackgen/ros"
PY="${PY:-$REPO/.venv/bin/python}"
DC=(docker compose -f "$HERE/compose.yaml" -p stackgen-ros)
mkdir -p "$OUT"

running() { [ -n "$("${DC[@]}" ps -q ros 2>/dev/null)" ]; }
up() { running || "${DC[@]}" up -d ros >/dev/null; }
in_ctr() { "${DC[@]}" exec -T ros /entrypoint.sh "$@"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  build)
    docker buildx build --resource cpu-quota=800000 --resource cpu-period=100000 \
      -t stackgen-ros:jazzy --load "$HERE" ;;
  up)
    up; "${DC[@]}" ps ;;
  shell)
    up
    if [ $# -eq 0 ]; then "${DC[@]}" exec ros /entrypoint.sh bash; else in_ctr "$@"; fi ;;
  gui)
    arm=0; [ "${1:-}" = "--arm" ] && { arm=1; shift; }
    if [ $arm = 1 ]; then world="${1:-$OUT/worlds/check_e_ar4/world.sdf}"
    else world="${1:-$OUT/worlds/check_d_camera/world.sdf}"; fi
    world="$(cd "$(dirname "$world")" && pwd)/$(basename "$world")"
    case "$world" in "$OUT"/*) world="/ws/out/${world#"$OUT"/}" ;;
      *) echo "the world must be under $OUT (mounted at /ws/out)"; exit 1 ;; esac
    wdir="$(dirname "$world")"
    if [ $arm = 1 ]; then
      "${DC[@]}" --profile gui run --rm gui /entrypoint.sh ros2 launch \
        /ws/repo/tim_experiments/stack_datagen/ros/launch/ar4_world.launch.py \
        world:="$world" gui:=true moveit:=true rviz:=true
    else
      "${DC[@]}" --profile gui run --rm gui /entrypoint.sh bash -c \
        "export GZ_SIM_RESOURCE_PATH=$wdir/models:\$GZ_SIM_RESOURCE_PATH; exec gz sim -v2 $world"
    fi ;;
  test)
    checks=("$@"); [ ${#checks[@]} -eq 0 ] && checks=(a b c d e f)
    echo "== host: export worlds and MuJoCo references (venv python)"
    (cd "$PKG" && MUJOCO_GL=egl "$PY" -W ignore "$HERE/tests/prepare.py" "${checks[@]}")
    up
    rc=0
    for c in "${checks[@]}"; do
      f="$(ls "$HERE"/tests/check_"$c"_*.py 2>/dev/null | head -1 || true)"
      [ -z "$f" ] && { echo "no check named $c"; rc=1; continue; }
      echo "== check $c: $(basename "$f")"
      in_ctr python3 "/ws/repo/tim_experiments/stack_datagen/ros/tests/$(basename "$f")" || rc=1
    done
    echo "== summary"
    for c in "${checks[@]}"; do
      j="$(ls "$OUT"/checks/check_"$c"*.json 2>/dev/null | head -1 || true)"
      [ -n "$j" ] && "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['status'], r['check'], '-', r['summary'])" "$j"
    done
    exit $rc ;;
  down)
    "${DC[@]}" --profile gui down --remove-orphans ;;
  *)
    sed -n '2,11p' "$0"; exit 1 ;;
esac
