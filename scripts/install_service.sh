#!/usr/bin/env bash
# Install SkyLock's service on the platform server (once). After this, Detect on the website starts
# SkyLock for the right drone and camera by itself: no aircraft id, no settings file, no manual start.
#   sudo scripts/install_service.sh            (run from this SkyLock folder, as your normal user via sudo)
# Remove:  sudo systemctl disable --now skylock && sudo rm /etc/systemd/system/skylock.service /etc/skylock.env
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_NAME="${SUDO_USER:-$(id -un)}"
ENV_FILE="${PLATFORM_ENV:-/opt/drone-platform/infra/.env}"
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
[ -d "$WS/install" ] || { echo "build SkyLock first: scripts/build.sh" >&2; exit 1; }
SECRET=$(grep -E '^VISION_SECRET=' "$ENV_FILE" 2>/dev/null | cut -d= -f2-)
[ -n "$SECRET" ] || { echo "VISION_SECRET not found in $ENV_FILE (DEPLOY.md 9c)" >&2; exit 1; }
umask 077
{
  echo "VISION_SECRET=$SECRET"
  echo "PLATFORM_API=${PLATFORM_API:-http://127.0.0.1:8000}"
  echo "SKYLOCK_ARGS=${SKYLOCK_ARGS:-}"
} > /etc/skylock.env
chmod 600 /etc/skylock.env
cat > /etc/systemd/system/skylock.service <<UNIT
[Unit]
Description=SkyLock person tracker service for the Intelis Fleet Management System
After=network-online.target docker.service
Wants=network-online.target

[Service]
User=$USER_NAME
WorkingDirectory=$WS
EnvironmentFile=/etc/skylock.env
ExecStart=/usr/bin/python3 -u $WS/scripts/skylock_service.py
Restart=always
RestartSec=5
KillMode=mixed
TimeoutStopSec=20

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now skylock
sleep 2
systemctl --no-pager --lines=5 status skylock || true
echo
echo "Installed. Log:  journalctl -u skylock -f"
