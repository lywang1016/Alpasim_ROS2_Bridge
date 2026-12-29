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
export S="$H/Trajectory_Score_v1" V="$R/step_E/online_de03" Y="$R/step_D/online_de05"
export PYTHONPATH="$R:$J:$H:$S:$A:$HIST:$HIST/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
mode="$1"; shift
if [[ "$mode" == new ]]; then
    export P="$BASE/DE05_$(date +%Y%m%d_%H%M%S)"
    mkdir "$P" "$P"/{attempts,log,reviews,runs}
    export T="$(mktemp -d /tmp/de05.XXXXXXXX)"
    printf '%s\n' "$T" >"$P/scratch.txt"
    printf 'P=%q T=%q\n' "$P" "$T"
else
    export P="${P:?existing DE05 batch}"
    export T="${T:-$(cat "$P/scratch.txt")}"
fi
export PRE="${PRE:-$BASE/DE04_20261228_175910}"
export PA="$PRE/analysis" AR="$PRE/analysis/return" D="$T" X="$T/jobs" G="$T/log" O="$T/return" K="$T/task"
export XDG_CACHE_HOME="$T/cache" MPLCONFIGDIR="$T/mpl" RUFF_CACHE_DIR="$T/ruff"
if [[ "$mode" == new ]]; then
    mkdir -p "$G" "$X" "$O"/{fixed,tests,tables,evidence} "$T/before" "$K"
    echo "130b1aaf5540ce1489fffd4f4965413aaae784052f61470ab34f1bd33f00eb72  ${ZIP:?original DE05 task}" | sha256sum -c -
    unzip -qq "$ZIP" -d "$K"
    (cd "$K" && sha256sum -c SHA256SUMS) >"$G/input.sha.log"
    (cd "$AR" && sha256sum --quiet -c SHA256SUMS) >"$G/legacy_manifest.log"
    sha256sum "$ZIP" "$PRE/DE04_Score_v2_Return.zip" > "$G/archives"
    git status --short >"$G/before.status"
    git rev-parse HEAD >"$G/bridge.head"
    git -C "$N" rev-parse HEAD >"$G/native.head"
    git -C "$N" status --short >"$G/native.status"
    find step_{A,B,C,D,E} -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum >"$G/protected.sha256"
    for d in step_{B,C,D,E}; do mkdir "$T/before/$d"; cp "$d/README.md" "$T/before/$d/"; done
    "$PY" -B "$K/verify_road.py" >"$G/reference.log"
    "$PY" -B "$K/verify_road.py" --closed "$AR" --legacy >"$G/legacy.log"
    "$PY" -B "$Q/build.py" >"$G/stage.log"
fi
export PYTHONPATH="$T/host:$Q:$PYTHONPATH"
cd "$T"
case "$mode" in
new)
    "$PY" -B -m step_E.online_de03.preflight >"$G/clock.log"
    "$PY" -B -m step_E.online_de03.bundle >"$G/bundle.log"
    "$PY" -B "$Q/legacy_wire.py" >"$G/legacy_wire.log"
    (
        export PYTHONPATH="$T/host:$Q:$PA/DE04_Score_v2/tests:$PA/DE04_Score_v2/tools:$PYTHONPATH"
        "$PY" -B "$Q/fixed.py" >"$G/fixed.log"
        "$PY" -B "$K/verify_road.py" --actual "$O/fixed/production.npz" >"$G/actual.log"
        "$PY" -B "$Q/historical.py" >"$G/historical.log"
        "$PY" -B -m unittest -v test_de05 check_scoring test_legacy >"$G/tests.log" 2>&1
    )
    "$PY" -B "$Q/gates.py" offline | tee "$G/gates.log"
    ;;
s5)
    "$PY" -B "$Q/gates.py" offline
    "$PY" -B -m step_C.online_c02.host_check >"$G/host.log"
    "$PY" -B -u -m step_E.online_de03.batch --until E-S5 "$@"
    ;;
review)
    for group in B C D E; do
        if [[ ! -f "$X/tables/$group-S5/done.json" && -f "$P/reviews/$group-S5/gate.json" ]]; then
            if "$PY" -B -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["status"]!="PASS")' "$P/reviews/$group-S5/gate.json"; then
                "$PY" -B -u -m step_E.online_de03.outcome "$group-S5"
            fi
        fi
        "$PY" -B -u "$Q/export_runs.py" "$group-S5"
    done
    "$PY" -B -u "$Q/gates.py" s5 | tee "$G/s5_review.log"
    ;;
remaining)
    "$PY" -B "$Q/gates.py" offline
    "$PY" -B -u -m step_E.online_de03.batch "$@"
    ;;
score) "$PY" -B -u -m step_E.online_de03.score_batch "$@" ;;
export) "$PY" -B -u "$Q/export_runs.py" "$@" ;;
report)
    "$PY" -B -u "$Q/actor_s4.py" >"$G/actor11.log"
    "$PY" -B -u "$Q/report.py" >"$G/report.log"
    "$PY" -B -u "$Q/s5.py"
    "$PY" -B -u "$Q/contrast.py"
    "$PY" -B -u "$Q/solver_audit.py"
    "$PY" -B -u "$Q/narrative.py"
    ;;
pack) "$PY" -B -u "$Q/pack.py" ;;
*) exit 2 ;;
esac
