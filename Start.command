#!/bin/bash
cd "$(dirname "$0")"

echo "=========================================="
echo "Starting MicrostockForge..."
echo "=========================================="

# Activate environment if miniconda or venv exists
if [ -f "miniconda/bin/activate" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH="$(pwd)/miniconda/lib"
    source miniconda/bin/activate
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Run application
if command -v python3 &>/dev/null; then
    python3 app.py
else
    python app.py
fi
