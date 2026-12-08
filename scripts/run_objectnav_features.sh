#!/usr/bin/env bash
# Explicit launch only; no background process or automatic evaluation on install.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 ovon|hm3d_v2 RUN_ROOT [GPU]" >&2
  exit 2
fi
case "$1" in ovon|hm3d_v2) ;; *) echo "Only OVON and HM3D-v2 are enabled here" >&2; exit 2;; esac
export BENCHMARK_RUN_ROOT="$(realpath -m -- "$2")"
export BENCHMARK_GPU="${3:-${BENCHMARK_GPU:-4}}"
export TOPOCOMPASS_PROJECT_ROOT="${TOPOCOMPASS_PROJECT_ROOT:-$repo_root}"
export BENCHMARK_DATA_ROOT="${BENCHMARK_DATA_ROOT:-$TOPOCOMPASS_PROJECT_ROOT/data/benchmarks}"
export BENCHMARK_HARNESS_CONFIG="${BENCHMARK_HARNESS_CONFIG:-$repo_root/configs/harness_features.json}"
if [[ ! -f "$BENCHMARK_RUN_ROOT/${1}_subset.json" ]]; then
  echo "Prepare the fixed subset in RUN_ROOT first; see docs/HARNESS_FEATURES.md" >&2
  exit 2
fi
exec "${OBJECTNAV_PYTHON:-$BENCHMARK_DATA_ROOT/envs/ovon/bin/python}" \
  "$repo_root/benchmarks/run_benchmark.py" --benchmark "$1" --harness-config "$BENCHMARK_HARNESS_CONFIG"
