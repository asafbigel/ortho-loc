#!/usr/bin/env bash
# Ortho-Loc explorer on http://127.0.0.1:8812  (train/val only)
cd "$(dirname "$0")/.." && exec .venv/bin/python ui/server.py --port "${PORT:-8812}" "$@"
