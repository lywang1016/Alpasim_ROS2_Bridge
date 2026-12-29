#!/usr/bin/env bash
# Run from the existing Bridge checkout. Require caller-supplied local archive paths.
set -euo pipefail
export Q="$(cd "$(dirname "$0")" && pwd -P)"
export R="$(cd "$Q/../.." && pwd -P)"
cd "$R"
export N="${N:?official checkout}" BASE="${BASE:?archive root}" U="${U:?USDZ cache}"
export PY="$N/.venv/bin/python" HF_HOME="${HF_HOME:?model cache}"
export ORIG="${ORIG:-$BASE/DE03_20261228_105533}" W="$BASE/A01R_20261225_1025" F="$BASE/C01_20261226_175154"
export BP="$BASE/B02_20261227_094233" CP="$BASE/C02_20261226_192709" E02="$BASE/E02_ST_20261227_222230"
export HIST="$W/analysis_01/reproduce" KIT="$ORIG/analysis/DE03_Closed_Loop" OLD="$CP" E02_PLANS="$E02/return/plans"
export A="$R/step_A" H="$R/step_C/offline_c01" J="$R/step_C/online_c02" B="$R/step_B/online_b02" L="$R/step_B/cv_b01"
export S="$H/Trajectory_Score_v1" V="$R/step_E/online_de03" Y="$R/step_D/online_de04"
export PYTHONPATH="$R:$J:$H:$S:$A:$HIST:$HIST/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
mode="$1"; shift
if [[ "$mode" == new ]]; then
    export P="$BASE/DE04_$(date +%Y%m%d_%H%M%S)"
    mkdir "$P" "$P"/{attempts,log,reviews,runs}
    export T="$(mktemp -d /tmp/de04.XXXXXXXX)"
    printf '%s\n' "$T" >"$P/scratch.txt"
    printf 'P=%q T=%q\n' "$P" "$T"
else
    export P="${P:?existing DE04 directory}"
    export T="${T:-$(cat "$P/scratch.txt")}"
fi
export D="$T" X="$T/jobs" G="$T/log" O="$T/return" K="$T/DE04_Score_v2"
export XDG_CACHE_HOME="$T/cache" MPLCONFIGDIR="$T/mpl" RUFF_CACHE_DIR="$T/ruff"
if [[ "$mode" == new ]]; then
    mkdir -p "$G" "$X" "$O" "$T/before"
    echo "22b2668cd68ce8d2fd1e7b2acae28c5778598aa8157fede265aade02818f3476  ${ZIP:?DE04 input}" | sha256sum -c -
    unzip -qq "$ZIP" -d "$T"
    (cd "$K" && sha256sum --quiet -c SHA256SUMS)
    sha256sum "$ZIP" "$ORIG/DE03_Closed_Loop_Return.zip" > "$G/archives"
    git status --short >"$G/before.status"
    git -C "$N" status --short >"$G/native.status"
    find step_{A,B,C,D,E} -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum >"$G/protected.sha256"
    for d in step_{B,C,D,E}; do mkdir "$T/before/$d"; cp "$d/README.md" "$T/before/$d/"; done
    "$PY" -B "$K/run.py" test >"$G/test.log" 2>&1
    for scope in s5 focus all; do
        "$PY" -B "$K/run.py" local --raw "$ORIG" --cache "$F/cache" --scope "$scope" --out "$T/$scope" >"$G/$scope.log" 2>&1
    done
    "$PY" -B "$Q/build.py" new >"$G/stage.log"
    "$PY" -B -m step_C.online_c02.host_check >"$G/host.log"
    "$PY" -B -m step_E.online_de03.preflight >"$G/clock.log"
fi
export PYTHONPATH="$T/host:$Q:$K/tools:$PYTHONPATH"
cd "$T"
case "$mode" in
new)
    "$PY" -B -m step_E.online_de03.bundle >"$G/bundle.log"
    "$PY" -B -u "$Q/history.py" >"$G/check_history.log"
    (
      export PYTHONPATH="$K/tests:$PYTHONPATH"
      "$PY" -B "$K/tests/check_scoring.py"
      "$PY" -B "$K/tests/decision.py"
      "$PY" -B "$K/tests/replay.py" "$T/integrated"
      for f in "$T/integrated"/*; do cmp "$f" "$K/results/$(basename "$f")"; done
    ) >"$G/integrated.log" 2>&1
    PYTHONPATH="$K/tests:$PYTHONPATH" "$PY" -B "$Q/test_de04.py" >"$G/newtests.log" 2>&1
    ;;
batch) "$PY" -u -B -m step_E.online_de03.batch "$@" ;;
audit) for label in "$@"; do "$PY" -u -B -m step_E.online_de03.validate "$label"; done ;;
score) "$PY" -u -B -m step_E.online_de03.score_batch "$@" ;;
export) "$PY" -u -B "$Q/export_runs.py" "$@" ;;
pack) "$PY" -u -B "$Q/report.py"; "$PY" -u -B "$Q/pack.py" ;;
*) exit 2 ;;
esac
