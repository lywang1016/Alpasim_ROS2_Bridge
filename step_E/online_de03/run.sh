#!/usr/bin/env bash
# Execute from a Bridge checkout. All sessions are outside the repository.
set -euo pipefail
export R="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "$R"
export N="${N:-$HOME/projects/alpasim_official_edge}"
export BASE="${BASE:?archive root}" U="${U:?USDZ cache}"
export HF_HOME="${HF_HOME:-$HOME/data/huggingface}"
export PY="$N/.venv/bin/python" ZIP="${ZIP:-$HOME/Downloads/DE03_Closed_Loop.zip}"
export W="$BASE/A01R_20261225_1025" F="$BASE/C01_20261226_175154"
export CP="$BASE/C02_20261226_192709" BP="$BASE/B02_20261227_094233"
export E02="$BASE/E02_ST_20261227_222230"
export OLD="$CP" E02_PLANS="$E02/return/plans" HIST="$W/analysis_01/reproduce"
export A="$R/step_A" H="$R/step_C/offline_c01" J="$R/step_C/online_c02"
export S="$H/Trajectory_Score_v1" B="$R/step_B/online_b02" L="$R/step_B/cv_b01"
export Q="$R/step_E/online_de03" Y="$R/step_D/online_de03"
export PYTHONPATH="$R:$J:$H:$S:$A:$HIST:$HIST/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1
export GIT_OPTIONAL_LOCKS=0 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
stage="$1"
shift
if [[ "$stage" == new ]]; then
    export P="$BASE/DE03_$(date +%Y%m%d_%H%M%S)"
    mkdir "$P"
    mkdir "$P"/{attempts,log,reviews,runs}
    export D="$(mktemp -d /tmp/de03.XXXXXXXX)"
    printf '%s\n' "$D" >"$P/scratch.txt"
    printf 'P=%q D=%q\n' "$P" "$D"
else
    export P="${P:?set P to the existing new-format session root}"
    export D="${D:-$(cat "$P/scratch.txt")}"
fi
export G="$D/log" T="$D" X="$D/jobs" O="$D/return" K="$D/DE03_Closed_Loop" KIT="$D/DE03_Closed_Loop"
export XDG_CACHE_HOME="$D/cache" MPLCONFIGDIR="$D/mpl"
if [[ "$stage" == new ]]; then
    mkdir -p "$G/history" "$X" "$O" "$D/before"
    echo "54c0bb2d472a2e33d83cfac736e299322245db831a62be153ab63329836a4008  $ZIP" | sha256sum -c -
    unzip -qq "$ZIP" -d "$D"
    git status --short > "$G/pre.status"
    git -C "$N" status --short > "$G/native.status"
    cp -a step_E step_D "$D/before/"
    find step_A step_B step_C step_E -type f ! -path '*/online_de03/*' ! -path '*/__pycache__/*' ! -name README.md -print0 | sort -z | xargs -0 sha256sum >"$G/prior.sha256"
    { date -Is; df -h "$BASE" "$U"; nvidia-smi; } > "$G/host.log"
    { sha256sum -c "$KIT/protocol/"{baseline,r27,st_e02}.sha256
      (cd "$S" && sha256sum -c "$KIT/protocol/score.sha256")
    } > "$G/check_sources.log"
    bash "$KIT/check.sh" >"$G/check.log" 2>&1
    bash "$KIT/check_kernel.sh" >"$G/check_kernel.log" 2>&1
    { for folder in "$B/tests" "$J/tests" "$L/tests"; do
        PYTHONPATH="$L/tests:$PYTHONPATH" "$PY" -m unittest discover -v -s "$folder"
      done
      "$PY" -m unittest step_E.st_e02.test_search step_E.st_e02.test_acceptance
    } > "$G/existing2.log" 2>&1
    "$PY" -m step_C.online_c02.host_check > "$G/weights.log"
    "$PY" -m step_E.online_de03.preflight > "$G/assets.log"
    "$PY" "$KIT/audit/stage_core.py" "$R" "$T/core" > "$G/stage.log"
    "$PY" -m step_E.online_de03.bundle > "$G/bundle.log"
    cp "$T/core/e02.so" "$T/"
    cp "$T/bundleD/span.so" "$T/"
    "$PY" "$KIT/audit/check_core.py" "$T/bundleD" "$T/bundleD" > "$G/staged_core.log"
    tar --zstd -xf "$E02/development.tar.zst" -C "$T" validation/feed
    "$PY" -m step_E.online_de03.regression > "$G/regression.log"
    "$PY" -m step_D.online_de03.prefix > "$G/prefix.log"
    stage=resume
fi
case "$stage" in
    resume) "$PY" -u -B -m step_E.online_de03.batch "$@" ;;
    audit) for label in "$@"; do
             if compgen -G "$P/runs/$label/run-*/live/fault_*.npz" >/dev/null; then
                 "$PY" -B -m step_E.online_de03.stop "$label"
             elif compgen -G "$P/runs/$label/run-*/live/no_output.json" >/dev/null; then
                 "$PY" -B -m step_E.online_de03.failure "$label"
             else
                 "$PY" -B -m step_E.online_de03.validate "$label"
             fi
           done ;;
    post) "$PY" -m step_E.online_de03.score_batch
          "$PY" -m step_E.online_de03.detail_batch
          for seal in "$P"/reviews/*/run-*/stop_seal.json; do
              if [[ -f "$seal" ]]; then
                  label="$(basename "$(dirname "$(dirname "$seal")")")"
                  job="$P/runs/$label/$(basename "$(dirname "$seal")")"
                  if compgen -G "$job/live/fault_*.npz" >/dev/null; then
                      "$PY" -B -m step_E.online_de03.stopped_events "$label"
                  elif grep -q "ProtocolError: unknown geometry" "$job/launch.log"; then
                      "$PY" -B -m step_E.online_de03.map_retry "$job"
                      "$PY" -B -m step_E.online_de03.technical "$job"
                  fi
              fi
          done ;;
    package) "$PY" -m step_E.online_de03.pack ;;
    *) echo "Usage: bash $0 new|resume|audit|post|package" >&2; exit 2 ;;
esac
