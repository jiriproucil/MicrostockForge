#!/bin/bash
set -u
cd "$(dirname "$0")" || exit 1

PYTHON_CMD=""
for candidate in python3.11 python3.12 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && \
     "$candidate" -c 'import sys; raise SystemExit(sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)})' >/dev/null 2>&1; then
    PYTHON_CMD="$candidate"
    break
  fi
done

if [ -z "$PYTHON_CMD" ]; then
  echo "Python 3.10, 3.11 or 3.12 was not found."
  echo "Install Python from https://www.python.org/downloads/macos/ and run this file again."
  read -r -p "Press Enter to close..."
  exit 1
fi

if [ ! -x "venv/bin/python" ]; then
  echo "Creating a private MicrostockForge environment..."
  "$PYTHON_CMD" -m venv venv || {
    read -r -p "Environment creation failed. Press Enter to close..."
    exit 1
  }
fi

if [ ! -f ".microstockforge-3-runtime-ready" ]; then
  "venv/bin/python" install_dependencies.py || {
    read -r -p "Setup failed. Press Enter to close..."
    exit 1
  }
fi

"venv/bin/python" metadata_runtime.py || exit 1
"venv/bin/python" app.py
status=$?
if [ "$status" -ne 0 ]; then
  read -r -p "MicrostockForge stopped with an error. Press Enter to close..."
fi
exit "$status"

