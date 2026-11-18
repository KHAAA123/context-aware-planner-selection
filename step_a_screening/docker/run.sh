#!/usr/bin/env bash
# Mở (hoặc vào lại) container hospital_nav.
#   docker/run.sh                      # shell trong step_a_screening/
#   docker/run.sh "ros2 launch launch/step_a.launch.py map:=\$PWD/maps/hospital.yaml"
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$HERE/../.." && pwd)"          # /home/<user>/hospital_delivery_robot
IMAGE=hospital_nav:humble
NAME=hospital_nav
U=$(id -un)

TTY=(-i); [ -t 0 ] && TTY=(-it)
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  exec docker exec "${TTY[@]}" "$NAME" bash -lc "${*:-bash}"
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

GPU=()
if docker info 2>/dev/null | grep -q nvidia; then GPU=(--gpus all); fi
xhost +local: >/dev/null 2>&1 || true

exec docker run "${TTY[@]}" --name "$NAME" "${GPU[@]}" \
  --network host --ipc host \
  -e DISPLAY="${DISPLAY:-:0}" -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$PROJECT":/home/$U/hospital_delivery_robot \
  "$IMAGE" bash -lc "${*:-bash}"
