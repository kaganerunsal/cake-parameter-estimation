#!/usr/bin/env bash
# Create a self-contained virtual environment for cake_volume.py.
#   bash setup_env.sh            -> creates ./.venv and installs requirements.txt
#   .venv/bin/python cake_volume.py IMG.jpg --config params.yaml
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
echo
echo "Done. Run:  .venv/bin/python cake_volume.py <images> --config params.yaml"
