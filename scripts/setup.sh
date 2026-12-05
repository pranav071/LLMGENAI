#!/usr/bin/env bash
# One-time local setup (CPU). Usage: bash scripts/setup.sh [--gpu]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.11}
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
. .venv/bin/activate
pip install --upgrade pip
pip install -e ".[ml,api,dev]"
if [ "${1:-}" = "--gpu" ]; then pip install -r requirements-gpu.txt; fi
[ -f .env ] || cp .env.example .env
python -m modellens.cli validate-config
echo "Setup complete. Next: make demo   (or: python -m modellens.cli demo)"
