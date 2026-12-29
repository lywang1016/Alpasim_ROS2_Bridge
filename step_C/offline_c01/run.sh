#!/usr/bin/env bash
# Rebuild measurements from the exact A01R batch in a NEW output directory.
set -euo pipefail
: "${R:?Bridge checkout}" "${N:?native checkout}" "${W:?A01R batch}" "${U:?USDZ cache}"
: "${K:?unpacked C01 kit}" "${Z:?BEV01 archive}" "${P:?new absolute output directory}"
for p in "$R" "$N" "$W" "$U" "$K" "$Z" "$P"; do [[ $p = /* ]] || exit 2; done
for p in "$R" "$N" "$W" "$U" "$K"; do
    [[ "$(realpath -m "$P")/" != "$(realpath "$p")/"* ]] || { echo 'Use a separate directory.' >&2; exit 2; }
done
export L="$(cd "$(dirname "$0")" && pwd)" PY="$N/.venv/bin/python" A="$W/analysis_01/reproduce"
export O="$P/result" X="$P/cache" D="$P/workspace"
export T="$D/work" G="$D/gate" TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/cache" MPLCONFIGDIR="$D/mpl"
export PYTHONPATH="$L:$D/base/step_A:$A:$A/tools:$L/helpers:$L/Trajectory_Score_v1"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 GIT_OPTIONAL_LOCKS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
mkdir "$P"
mkdir -p "$O" "$X/audit" "$T" "$G" "$TMPDIR" "$D/base"
cd "$L"
rev=6220d802902bef2937bbeabe231c38a0bcde2b9e
git -C "$R" archive "$rev" step_A | tar -xf - -C "$D/base"
(cd "$K" && sha256sum --quiet --check SHA256SUMS)
for file in Trajectory_Score_v1/{scoring,dynamics,progress_score}.py helpers/replay.py; do
    cmp "$file" "$K/$file"
done
cmp span.cpp "$K/reference/BEV01/reproduce/span.cpp"
(cd "$K/Trajectory_Score_v1" && "$PY" -B -m unittest discover -v) > "$G/test_score.log" 2>&1
"$PY" -B "$K/helpers/test_replay.py" > "$G/test_replay.log" 2>&1
g++ -std=c++17 -O3 -fPIC -shared span.cpp -o "$T/span.so"
measure_stage(){
    local stage="$1"
    shift
    echo "$stage"
    /usr/bin/time -v -o "$T/$stage.time" "$@" > "$T/$stage.log" 2>&1 || {
        tail -20 "$T/$stage.log" >&2
        return 1
    }
}
snapshot_raw(){
    (cd "$W" && find raw -printf '%p %y %l %s %T@\n' | LC_ALL=C sort)
}
snapshot_raw > "$G/raw.before"
(cd "$W" && /usr/bin/time -v -o "$G/pre.time" sha256sum --quiet --check RAW_SHA256SUMS)
echo PASS > "$G/pre.ok"
measure_stage prepilot "$PY" -B prepare.py S1c S2 S4 S5
measure_stage pilot "$PY" -B compute.py pilot
measure_stage rest "$PY" -B prepare.py S3 R1
measure_stage dyn "$PY" -B "$K/Trajectory_Score_v1/audit_dynamics.py" --raw "$W/raw" --out "$X/dyn_proxy"
measure_stage run "$PY" -B compute.py run
"$PY" -B guard.py
# Outcome data can now be decoded by separate processes.
"$PY" -B "$K/audit_only/check.py" "$O/replay" > "$O/historical_check.json"
"$PY" -B "$K/audit_only/build_reference.py" "$Z" "$G/from_bev" > "$T/baseline.log"
for name in reference.csv opportunities_19.csv baseline.json; do cmp "$G/from_bev/$name" "$K/audit_only/$name"; done
ingest="$K/reference/BEV01/reproduce/ingest.py"
measure_stage rehydrate env T="$X/audit" "$PY" -B "$ingest" S1c S2 S3 S4 S5 R1
measure_stage vector "$PY" -B geometry_check.py
measure_stage scalar "$PY" -B dynamics_check.py
"$PY" -B "$K/helpers/replay.py" "$O/inputs.npz" "$X/supplied_replay" > "$T/separate.log"
for name in decisions.csv candidates.csv; do cmp "$O/replay/$name" "$X/supplied_replay/$name"; done
measure_stage cross "$PY" -B crosscheck.py
measure_stage tables "$PY" -B tables.py
measure_stage unit "$PY" -B test_c01.py
measure_stage review "$PY" -B review.py
measure_stage plots "$PY" -B figures.py
"$PY" -B "$ingest" after
snapshot_raw > "$G/raw.after"
cmp "$G/raw.before" "$G/raw.after"
(cd "$W" && /usr/bin/time -v -o "$T/post.time" sha256sum --quiet --check RAW_SHA256SUMS)
echo PASS > "$G/post.ok"
"$PY" -B guard.py
echo "Complete. Measurements: $O   Figures: $G/figures"
