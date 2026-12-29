#!/usr/bin/env bash
# Read-only CPU replay in the original Bridge repository. Do not source this script.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export R="$root"
export N="${N:?official checkout}"
export W="${W:-${BASE:?archive root}/A01R_20261225_1025}"
export F="${F:-${BASE:?archive root}/C01_20261226_175154}"
export U="${U:?USDZ cache}"
export A="$R/step_A" H="$R/step_C/offline_c01" L="$R/step_C/online_c02"
export C="$R/step_C" Z="$W/analysis_01/reproduce"
export PY="${PY:-$N/.venv/bin/python}"
export PYTHONPATH="$R:$L:$H:$H/Trajectory_Score_v1:$A:$Z:$Z/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
test -x "$PY"
test -s "$F/result/lock.json"
test -s "$W/raw/jobs.csv"
test -s "$A/a_pilot/native.py"
test -s "$H/span.cpp"
test -s "$L/world.py"
if [[ "$#" != 1 || "$1" != /* || -e "$1" ]]; then
    echo "Usage: bash step_B/cv_b01/run_a01r.sh /absolute/new/output_dir" >&2
    exit 2
fi
mkdir -- "$1"
export D="$1" O="$1/assessment" X="$1/forecast" K="$R/step_B/cv_b01" T="$1/work"
mkdir "$T"
cd "$R"
"$PY" -B -c 'import shapely as s; assert hasattr(s,"polygons") and hasattr(s,"STRtree"),"Shapely 2 required"'
printf '%s  %s\n' 0c81446b8ac69b31b5d7c2a91955329cf8f262ec50182d742296e8fdddad6e12 "$H/span.cpp" | sha256sum -c -
g++ -std=c++17 -O3 -shared -fPIC "$H/span.cpp" -o "$T/span.so"
"$PY" -B -m unittest discover -v -s "$K/tests" 2>&1 | tee "$D/tests.log"
"$PY" -B -u -m step_B.cv_b01.predict_local "$W" "$F" "$X" 2>&1 | tee "$D/predict.log"
"$PY" -B -u -m step_B.cv_b01.assess_local "$F" "$X" "$O" 2>&1 | tee "$D/assess.log"
printf 'Offline paired assessment complete. Results at %s\n' "$O"
