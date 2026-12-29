#!/usr/bin/env bash
# Post-seal checks. Output goes to a new directory outside the run.
set -euo pipefail
if [[ "$#" != 3 || "$1" != /* || "$2" != /* || "$3" != /* || -e "$3" ]]; then
    echo "Usage: bash step_B/cv_b01/checks/verify.sh /B01_run /C02_return /new_check_dir" >&2
    exit 2
fi
export R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$R"
export N="${N:?official checkout}"
export W="${W:-${BASE:?archive root}/A01R_20261225_1025}"
export F="${F:-${BASE:?archive root}/C01_20261226_175154}"
export U="${U:?USDZ cache}"
export PY="${PY:-$N/.venv/bin/python}"
export K="$R/step_B/cv_b01" H="$R/step_C/offline_c01" A="$R/step_A"
export X="$1/forecast" T="$1/work" O="$3"
export PYTHONPATH="$R:$R/step_C/online_c02:$H:$H/Trajectory_Score_v1:$A"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
test -s "$X/sealed.json"
test -s "$1/assessment/horizons.csv"
test -s "$T/span.so"
test -s "$2/clocks.csv"
mkdir -- "$O"
mkdir "$O/diagnostics" "$O/examples" "$O/logs"
"$PY" -B -u -m step_B.cv_b01.checks.replay "$W" "$F" "$1" "$O/diagnostics" 2>&1 | tee "$O/logs/replay.log"
"$PY" -B -u -m step_B.cv_b01.checks.inputs "$W" "$F" "$U" "$2" "$1" "$O/diagnostics" 2>&1 | tee "$O/logs/inputs.log"
"$PY" -B -u -m step_B.cv_b01.checks.metrics "$F" "$1" "$O/diagnostics" 2>&1 | tee "$O/logs/metrics.log"
"$PY" -B -u -m step_B.cv_b01.checks.pixels "$F" "$1" "$O/diagnostics" 2>&1 | tee "$O/logs/pixels.log"
"$PY" -B -u -m step_B.cv_b01.checks.examples "$F" "$1" "$O" 2>&1 | tee "$O/logs/examples.log"
"$PY" -B -m step_B.cv_b01.checks.figures "$O" 2>&1 | tee "$O/logs/figures.log"
"$PY" -B -m step_B.cv_b01.sample_check "$2" "$O/diagnostics/partial_xy.csv" 2>&1 | tee "$O/logs/partial.log"
echo "PASS. See $O/diagnostics and $O/examples."
