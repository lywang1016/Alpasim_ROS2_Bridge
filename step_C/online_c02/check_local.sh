#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$L"
g++ -std=c++17 -O3 -shared -fPIC "$H/span.cpp" -o "$T/span.so"
"$PY" -B -m unittest discover -s tests -v >"$G/core.log" 2>&1
"$PY" -B checks/check_span.py "$H/span.cpp" >"$G/span.log" 2>&1
"$PY" -B checks/check_a01r.py "$F/C01_A01R_Return.zip" --score-dir "$H/Trajectory_Score_v1" >"$G/time.log" 2>&1
"$PY" -B checks/check_cache.py "$H" "$F" >"$G/cache.log" 2>&1
(cd "$W" && sha256sum --quiet -c RAW_SHA256SUMS)
echo PASS >"$G/raw.before"
test -s "$G/raw.before"
"$PY" -B -u -m step_C.online_c02.history >"$T/history.log" 2>&1
cat "$G/history/PASS.json"
