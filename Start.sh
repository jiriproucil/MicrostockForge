#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "$0")" || exit 1

if [ "$(uname -s)" != "Linux" ]; then
  echo "Use Start.bat on Windows or Start.command on macOS."
  exit 1
fi

PYTHON_CMD=""
for candidate in venv/bin/python python3.11 python3.12 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && \
     "$candidate" -c 'import sys; raise SystemExit(sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)})' >/dev/null 2>&1; then
    PYTHON_CMD="$candidate"
    break
  fi
done

if [ -z "$PYTHON_CMD" ]; then
  echo "Install 64-bit Python 3.10, 3.11 or 3.12, including venv and Tk support."
  exit 1
fi
if ! "$PYTHON_CMD" -c 'import tkinter, venv' >/dev/null 2>&1; then
  echo "Python Tk or venv support is missing."
  echo "Ubuntu/Debian/Mint: sudo apt install python3-venv python3-tk"
  echo "Use packages matching your selected Python version: $PYTHON_CMD"
  exit 1
fi
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
  echo "A graphical desktop session is required. Run this launcher from your desktop terminal."
  exit 1
fi

if [ ! -x "venv/bin/python" ]; then
  echo "Creating a private MicrostockForge environment..."
  "$PYTHON_CMD" -m venv venv || exit 1
fi
if [ ! -f ".microstockforge-3-runtime-ready" ]; then
  "venv/bin/python" install_dependencies.py || exit 1
fi

"venv/bin/python" metadata_runtime.py || exit 1
exec "venv/bin/python" app.py
