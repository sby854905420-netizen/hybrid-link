#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 examples/catalog.py
exec ./run.sh --dataset BIRD --input-dir run/example --method bm25 --tag demo
