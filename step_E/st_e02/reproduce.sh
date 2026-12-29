#!/usr/bin/env bash
# Offline only. Execute in a fresh output directory, separate from the read-only inputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export R="$PWD" N="${N:-$HOME/projects/alpasim_official_edge}"
export PY="$N/.venv/bin/python" ZIP="${ZIP:-$HOME/Downloads/E02_ST_Speed.zip}"
export BASE="${BASE:?archive root}" U="${U:?USDZ cache}"
export D="${E02_OUTPUT:-$BASE/E02_ST_$(date +%Y%m%d_%H%M%S)}"
test ! -e "$D"
test -d "$U"
test -x "$PY"
test -f "$ZIP"
export V="$D/validation" O="$D/out" G="$D/log" T="$D" X="$D/jobs" K="$D/E02_ST_Speed"
export BP="$BASE/B02_20261227_094233" CP="$BASE/C02_20261226_192709" F="$BASE/C01_20261226_175154"
export W="$BASE/A01R_20261225_1025" OLD="$BASE/E01_20261227_194535"
export P="$OLD" H="$R/step_C/offline_c01" J="$R/step_C/online_c02" Z="$BASE/E01_R2_20261227_205550/final"
export S="$H/Trajectory_Score_v1" OUTPUT_ROOT="$P" B="$R/step_E/st_e02"
export PYTHONPATH="$R:$J:$H:$S:$R/step_A:$W/analysis_01/reproduce:$W/analysis_01/reproduce/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg MPLCONFIGDIR="$D/mpl" XDG_CACHE_HOME="$D/cache"
mkdir -p "$G" "$V" "$O"
exec > >(tee "$G/reproduce.log") 2>&1
printf '%s  %s\n' 2b901bf999fd8e65c0e4d3ecc0ec06418a18a16488f91f7fd09d10315d88f395 "$ZIP" | sha256sum -c -
unzip -q "$ZIP" -d "$D"
(cd "$K" && sha256sum --quiet -c SHA256SUMS && "$PY" -B audit/test_kit.py)
sha256sum --quiet -c "$K/reference/r27.sha256"
(cd "$S" && sha256sum --quiet -c "$K/reference/score.sha256")
(cd "$Z/.." && sha256sum --quiet -c "$K/reference/r2_inputs.sha256")
(cd "$BP/return" && sha256sum --quiet -c "$K/reference/b02_tables.sha256")
for tag in clock witness; do
    "$PY" -B "$K/audit/check_$tag.py" --repo "$R" --score "$S" --r2 "$Z/.." --out "$V/$tag.csv"
done
g++ -std=c++17 -O3 -fPIC -shared "$H/span.cpp" -o "$T/span.so"
g++ -O3 -std=c++17 -fPIC -shared "$B/kernel.cpp" -o "$T/e02.so"
"$PY" -m step_E.stomp_e01.precheck "$BASE" "$V/input"
diff -qr "$Z/input" "$V/input"
"$PY" -c 'from step_E.stomp_e01.regression import support; from pathlib import Path; import sys; support(Path(sys.argv[1]))' "$V"
e02() { "$PY" -m "step_E.st_e02.$1" "${@:2}"; }
e02 bind E
e02 bind D
e02 crosscheck
"$PY" -m unittest -v step_E.st_e02.test_search step_E.st_e02.test_acceptance
e02 isolation subsets
# The two parallel pilots test independent rebuilds. Neither participates in selection.
for target in dev2 pilot; do
    for scope in smoke more; do
        for b in E D; do e02 replay "$b" "$scope" "$D/$target" 12; done
    done
done
e02 isolation "$D/dev2"
for b in E D; do e02 replay "$b" smoke "$D/serial" 1; done
e02 seal freeze
for scope in main extra; do
    for b in E D; do
        /usr/bin/time -v "$PY" -m step_E.st_e02.replay "$b" "$scope" "$D/final" 12 2>&1 | tee "$G/full_${b}_$scope.log"
    done
done
e02 seal seal
e02 cached_roads
e02 audit
mkdir -p "$O/frozen_score"
cp "$S"/{dynamics,progress_score,scoring}.py "$O/frozen_score/"
cp "$B/verify.py" "$O/"
for tool in export tables analysis extras confirm blind figures; do e02 "$tool"; done
"$PY" -B "$O/verify.py" "$O"
echo "Evidence $O"
# Propagate the kit's road rejection as a non-zero exit.
"$PY" -B "$K/audit/check_return.py" "$O/tables/gate.csv"

