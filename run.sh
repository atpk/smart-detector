#!/bin/bash
# Start Health Monitor on the Pi's desktop (works from SSH, or on boot via the
# labwc autostart script — see ~/.config/labwc/autostart)
cd "$(dirname "$(readlink -f "$0")")" || exit 1
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}" DISPLAY="${DISPLAY:-:0}"
export PYTHONUNBUFFERED=1
exec .venv/bin/python main.py "$@" >> run.log 2>&1
