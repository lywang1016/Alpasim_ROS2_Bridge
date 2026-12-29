#!/usr/bin/env bash
# Recompute the spatial experiment on the five archived development scenes only.
set -euo pipefail
cd "$(dirname "$0")/.."
export R="$PWD"
export BASE="${BASE:?archive root}" U="${U:?USDZ cache}"
export N="${N:-$HOME/projects/alpasim_official_edge}" ZIP="${ZIP:-$HOME/Downloads/E01_STOMP_Offline.zip}"
export PY="${PY:-$N/.venv/bin/python}" W="$BASE/A01R_20261225_1025"
export BP="$BASE/B02_20261227_094233" CP="$BASE/C02_20261226_192709" F="$BASE/C01_20261226_175154"
export H="$R/step_C/offline_c01" J="$R/step_C/online_c02"
export P="${OUTPUT_ROOT:-$BASE/E01_$(date +%Y%m%d_%H%M%S)}"
export OUTPUT_ROOT="$P"
test -x "$PY"
test -d "$U"
test -d "$BP/return"
test -f "$ZIP"
test ! -e "$P"
mkdir "$P"
export D="$(mktemp -d)" G="$P/log" Z="$P/analysis" O="$P/results"
export T="$D" K="$D/E01_STOMP_Offline" X="$D/jobs"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export POLARS_MAX_THREADS=2 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$D/mpl" XDG_CACHE_HOME="$D/cache"
export PYTHONPATH="$R:$J:$H:$H/Trajectory_Score_v1:$R/step_A:$W/analysis_01/reproduce:$W/analysis_01/reproduce/tools"
mkdir "$G" "$Z" "$O"
exec > >(tee "$G/reproduce.log") 2>&1
printf '%s\n' "$P"
printf '%s  %s\n' 1c92e09fd0871d32c3a1669f76d8f29afe6dea81cad93f182ce9f08df3fc8691 "$ZIP" | sha256sum -c -
unzip -q "$ZIP" -d "$D"
(cd "$K" && sha256sum -c SHA256SUMS)
for root in "$BP" "$CP"; do (cd "$root/return" && sha256sum --quiet -c SHA256SUMS); done
g++ -std=c++17 -O3 -fPIC -shared "$H/span.cpp" -o "$T/span.so"
bash step_E/run_e01.sh test
bash step_E/run_e01.sh check
"$PY" -m step_E.stomp_e01.precheck "$BASE" "$Z/input"
bash step_E/run_e01.sh smoke
"$PY" -m step_E.controlled "$Z/controlled"
"$PY" -m step_E.archive_check "$F/C01_A01R_Return.zip" "$CP/C02_Online_BEV_Return.zip" \
    "$BP/B02_Closed_Loop_Return.zip" "$Z/archive"
bash step_E/run_e01.sh full
bash step_E/run_e01.sh sensitivity
for mode in history full sensitivity refine; do "$PY" -m step_E.stomp_e01.audit "$mode"; done
"$PY" -m step_E.stomp_e01.regression
"$PY" -m step_E.stomp_e01.evidence
"$PY" -m step_E.stomp_e01.tables "$O"
"$PY" -m step_E.stomp_e01.contrast
"$PY" -m step_E.stomp_e01.figures
"$PY" -m step_E.stomp_e01.catalog
(cd "$O" && find . -type f ! -name SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
"$PY" step_E/verify_return.py "$O"
printf 'Results %s\n' "$O"
