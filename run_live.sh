#!/usr/bin/env bash
# Live Ortho-Loc explorer on the data shipped in this repo (Munich/TUM zero-shot area, 16 scans, CPU).
# Open http://127.0.0.1:8812/?area=tum  (in Codespaces: the forwarded port 8812).
cd "$(dirname "$0")"
export ORTHO_ONLY_CACHED=1
exec "${PYTHON:-python3}" ui/server.py --port "${PORT:-8812}" --device cpu --area tum "$@"
