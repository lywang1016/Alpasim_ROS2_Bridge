#!/usr/bin/env bash
# Offline only. Refuse to reuse output paths or substitute newer sessions.
set -euo pipefail
cd "$(dirname "$0")/.."
export R="$PWD" N="${N:-$HOME/projects/alpasim_official_edge}"
export BASE="${BASE:?archive root}" U="${U:?USDZ cache}"
export PY="${PY:-$N/.venv/bin/python}" ZIP="${ZIP:-$HOME/Downloads/E01_R2_STOMP.zip}"
export BP="$BASE/B02_20261227_094233" CP="$BASE/C02_20261226_192709" F="$BASE/C01_20261226_175154"
export W="$BASE/A01R_20261225_1025" OLD="$BASE/E01_20261227_194535"
export P="$OLD" H="$R/step_C/offline_c01" J="$R/step_C/online_c02"
export Z="${R2_OUTPUT:-$BASE/E01_R2_$(date +%Y%m%d_%H%M%S)}"
test ! -e "$Z"
test -d "$U"
test -f "$OLD/full/decisions.csv"
test -x "$PY"
test -f "$ZIP"
mkdir "$Z"
export D="$(mktemp -d)" G="$Z/log" O="$Z/results" AUX="$Z"
export K="$D/E01_R2" T="$D" X="$D/jobs" OUTPUT_ROOT="$Z/baseline"
export PYTHONPATH="$R:$J:$H:$H/Trajectory_Score_v1:$R/step_A:$W/analysis_01/reproduce:$W/analysis_01/reproduce/tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg MPLCONFIGDIR="$D/mpl" XDG_CACHE_HOME="$D/cache"
unset PREV
mkdir "$G" "$O"
exec > >(tee "$G/reproduce.log") 2>&1
echo "$Z"
printf '%s  %s\n' 13cf4ce1ed8aa9288acab102e2f76ec89a415461c486a1f54807b48b023f958e "$ZIP" | sha256sum -c -
unzip -q "$ZIP" -d "$D"
(cd "$K" && sha256sum -c SHA256SUMS && "$PY" -B audit/test_checker.py)
(cd "$OLD/results" && sha256sum --quiet -c SHA256SUMS)
g++ -std=c++17 -O3 -fPIC -shared "$H/span.cpp" -o "$T/span.so"
bash step_E/run_e01.sh test
bash step_E/run_e01.sh check
"$PY" -m step_E.stomp_e01.precheck "$BASE" "$Z/input"
diff -qr "$OLD/analysis/input" "$Z/input"
bash step_E/run_e01.sh smoke
"$PY" - <<'PY'
import hashlib,csv,os
from pathlib import Path
import numpy as np
p=Path(os.environ["OLD"])
for r in csv.DictReader((p/"results/local_files.csv").open()):
    with open(r["path"],"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=r["sha256"]:
            raise ValueError(r["path"])
snap=list(Path(os.environ["Z"]).glob("baseline/smoke/paths/*.npz"))
if len(snap)!=46:
    raise ValueError("historical smoke count")
for f in snap:
    with np.load(f) as a,np.load(p/"full/paths"/f.name) as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k])
PY
"$PY" -m step_E.stomp_e01.audit history
"$PY" -m step_E.controlled "$Z/controlled"
cp -R "$Z/controlled" "$Z/e01_controlled"
"$PY" -m step_E.stomp_e01.regression
"$PY" -m step_E.stomp_r2.prepare
cp step_E/docs/r2_config.json "$Z/config.json"
"$PY" -m step_E.stomp_r2.controlled "$Z/final_controlled.csv"
"$PY" -m step_E.stomp_r2.diagnostics "$Z/diagnostics"
# Stable seeds and fixed schedule. Workers only affect throughput.
workers="${WORKERS:-10}"
for variant in ablate knots smoke main extra; do
    target="$variant"
    case "$variant" in
        ablate) target=compare ;;
        knots) target=knots_final ;;
    esac
    "$PY" -m step_E.stomp_r2.replay "$variant" "$Z/$target" r8 "$workers"
done
for target in refs oldextra main extra compare knots_final; do
    "$PY" -m step_E.stomp_r2.inspect "$target" "$Z/review_$target" "$workers"
    "$PY" -m step_E.stomp_r2.sweep "$target" "$Z/sweep_$target" "$workers"
done
"$PY" -m step_E.stomp_r2.depth "$Z/native_depth.csv"
"$PY" -m step_E.stomp_r2.evidence
"$PY" -m step_E.stomp_r2.export "$O" "$O"
"$PY" -B "$K/audit/check_r2.py" "$O/gate.csv" > "$O/gate_check.json"
"$PY" -m step_E.stomp_r2.cases "$workers"
"$PY" -B step_E/verify_r2.py "$O" "$Z"
echo "Results $O"

