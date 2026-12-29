#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
# Wizard writes a naive run_time. Prometheus in the pinned image reads it as UTC.
export TZ=UTC
export PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
if [[ -n "${https_proxy:-}${HTTPS_PROXY:-}" ]]; then unset all_proxy ALL_PROXY; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
exec python3 -B experiments/dispatch.py "$@"
