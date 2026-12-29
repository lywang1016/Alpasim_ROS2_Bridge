#!/usr/bin/env bash
# Historical verification only. Point BATCH to the completed B02 directory on the data disk.
set -euo pipefail
: "${BATCH:?completed archive}" "${D:?new scratch directory}"
export P="$D/replay"
source "$(dirname "$0")/env.sh"
cd "$R"
test ! -e "$P"
test -s "$BATCH/return/tests/container.json"
mkdir "$P"
mkdir "$P/reviews"
ln -s "$BATCH/runs" "$P/runs"
cp "$BATCH/return/tests/container.json" "$G/container.json"
g++ -std=c++17 -O3 -shared -fPIC "$H/span.cpp" -o "$T/span.so"
"$PY" -B -u -m step_B.online_b02.history >"$G/history.log" 2>&1
for item in "$BATCH"/runs/*/run-*; do
    if [[ ! -e "$item/finished.json" ]]; then
        "$PY" -B -m step_B.online_b02.mask_audit "$item"
    fi
done
for label in shadow-S2 B-S2 B-S4 B-S5 B-S1c B-S3; do
    for module in validate post cache_check exposure; do
        "$PY" -B -u -m "step_B.online_b02.$module" "$label" >"$T/$module-$label.log" 2>&1
    done
    for name in observations choices scores recorded replay_check geometry controls prefix_checks; do
        cmp "$P/reviews/$label/$name.csv" "$BATCH/reviews/$label/$name.csv"
    done
done
"$PY" -B -u -m step_B.online_b02.exposure A-S2 C-S2 A-S4 C-S4 A-S5 C-S5 A-S1c C-S1c A-S3 C-S3
bash "$Q/tables.sh"
for name in clocks observations choices scores controls outcomes events ttc target_summary risk_summary matched_windows; do
    cmp "$O/$name.csv" "$BATCH/return/$name.csv"
done
echo "Replay agreement. Derived data in $O."
