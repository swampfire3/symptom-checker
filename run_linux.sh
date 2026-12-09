#!/usr/bin/env bash
# Set up and start the Educational Symptom Checker on Linux (or macOS).
# Run it with:  ./run_linux.sh   (or: bash run_linux.sh)
# First run: creates .venv, installs the pinned packages, and trains the
# model (a few minutes). Later runs start the app straight away.
# Use another interpreter with:  PYTHON=python3.13 ./run_linux.sh

set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "$PY was not found. Install Python 3.12 or newer, for example:" >&2
    echo "  sudo apt install python3 python3-venv" >&2
    exit 1
fi

if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "Python 3.12 or newer is required; $PY is $("$PY" --version 2>&1)." >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    echo "Creating the virtual environment in .venv ..."
    if ! "$PY" -m venv .venv; then
        echo "Could not create .venv. On Debian or Ubuntu: sudo apt install python3-venv" >&2
        rm -rf .venv
        exit 1
    fi
fi

echo "Installing the pinned packages (fast when already installed) ..."
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.lock

if [ ! -f models/symptom_disease_model.joblib ]; then
    echo "Training the model, this takes a few minutes the first time ..."
    .venv/bin/python train_model.py
fi

echo
echo "Symptom checker running at http://127.0.0.1:5000"
echo "Open that address in your browser. Press Ctrl+C here to stop."
echo
exec .venv/bin/python -m flask --app app run
