#!/usr/bin/env bash
# Track through the Intelis Fleet Management System (the website is the console). Run on the server.
#   scripts/run_platform.sh <aircraft-id> [passive:=true] [weights:=...]
# The aircraft id is in the live view's address (…/index.html?aircraft=<id>).
# VISION_SECRET is read from the platform's infra/.env (or set it in the environment).
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AIRCRAFT="$1"; shift || true
if [ -z "$AIRCRAFT" ]; then echo "usage: $0 <aircraft-id> [passive:=true]" >&2; exit 1; fi
ENV_FILE="${PLATFORM_ENV:-/opt/drone-platform/infra/.env}"
if [ -z "$VISION_SECRET" ] && [ -r "$ENV_FILE" ]; then
  VISION_SECRET=$(grep -E '^VISION_SECRET=' "$ENV_FILE" | cut -d= -f2-)
fi
if [ -z "$VISION_SECRET" ]; then echo "VISION_SECRET is not set (add it to $ENV_FILE, see DEPLOY.md)" >&2; exit 1; fi
export VISION_SECRET
API="${PLATFORM_API:-http://127.0.0.1:8000}"
CAM=$(curl -fsS "$API/api/internal/vision/$VISION_SECRET/camera?aircraft=$AIRCRAFT" | python3 -c 'import json,sys; print(json.load(sys.stdin)["url"])') \
  || { echo "No camera for this aircraft on the platform (add one: Fleet > Manage > Cameras)" >&2; exit 1; }
ROS_SETUP=$(ls /opt/ros/{humble,jazzy}/setup.bash 2>/dev/null | head -1)
source "$ROS_SETUP"
source "$WS/install/setup.bash"
export TRACKING_WS="$WS"
if pgrep -f "[t]racking.launch.py|[r]eal.launch.py" >/dev/null; then
  echo "Another tracking stack is running. Stop it first: scripts/stop.sh" >&2
  exit 1
fi
exec ros2 launch tracker_bringup platform.launch.py aircraft:="$AIRCRAFT" camera_url:="$CAM" "$@"
