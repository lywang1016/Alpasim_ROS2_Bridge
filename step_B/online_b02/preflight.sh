#!/usr/bin/env bash
# Run only before a new batch; no simulator or inference is invoked.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$R"
test "$(dirname "$P")" = "$BASE"
test ! -e "$P"
test ! -e "$T/bundle"
findmnt -T "$BASE"
df -h "$BASE" "$D"
git status --porcelain >"$G/bridge.before"
git -C "$N" -c lfs.storage="$T/lfs" status --porcelain >"$G/official.before"
test ! -s "$G/official.before"
printf '%s  %s\n' 1a27897e22cc5946f549f0bb28d9a725495a6f5f794a4f82567e3bc1353878db "$ZIP" | sha256sum -c -
if [[ ! -d "$K" ]]; then unzip -q "$ZIP" -d "$D"; fi
(cd "$K" && sha256sum -c SHA256SUMS >"$G/kit.log" && bash check_session.sh >"$G/session.log" 2>&1)
cmp "$Q/session.py" "$K/step_B/online_b02/session.py"
sha256sum --quiet -c "$BOUT/return/evidence/step_AC.sha256"
grep '  step_B/cv_b01/' "$BOUT/return/evidence/step_B.sha256" | sha256sum --quiet -c -
(cd "$OLD/return" && sha256sum --quiet -c SHA256SUMS)
(cd "$BOUT/return" && sha256sum --quiet -c SHA256SUMS)
(cd "$W" && sha256sum --quiet -c RAW_SHA256SUMS)
echo PASS >"$G/raw.before"
"$PY" -B "$K/review/verify_b01.py" "$BOUT/B01_CV_BEV_Return.zip" "$OLD/C02_Online_BEV_Return.zip" "$G/b01_summary" >"$G/b01.log"
g++ -std=c++17 -O3 -shared -fPIC "$H/span.cpp" -o "$T/span.so"
"$PY" -B -m unittest discover -v -s "$L/tests" >"$G/b01tests.log" 2>&1
"$PY" -B -m step_B.online_b02.history >"$G/history.log" 2>&1
"$PY" -B -m step_B.online_b02.bundle >"$G/container.log" 2>&1
"$PY" -B -m step_C.online_c02.host_check >"$G/host.log" 2>&1
mkdir "$P"
mkdir "$P/runs" "$P/reviews"
echo "Preflight complete. Batch output root $P"
