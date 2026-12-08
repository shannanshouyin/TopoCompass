#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TOPOCOMPASS_PROJECT_ROOT="${TOPOCOMPASS_PROJECT_ROOT:-$repo_root}"
export BENCHMARK_HARNESS_CONFIG="${BENCHMARK_HARNESS_CONFIG:-$repo_root/configs/harness_features.json}"
export PYTHONPATH="$repo_root:$TOPOCOMPASS_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "${VLN_PYTHON:-python}" -m vln_harness.runner "$@"
