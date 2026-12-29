#!/usr/bin/env bash
# Check historical inputs against sealed manifests and the effective runtime tree.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$R"
git status --porcelain >"$G/bridge.after"
git -C "$N" -c lfs.storage="$T/lfs" status --porcelain >"$G/official.after"
test ! -s "$G/official.after"
(
    echo "Native" "$(git -C "$N" rev-parse HEAD)"
    echo "Bridge" "$(git rev-parse HEAD)"
    echo "Handoff"
    (cd "$K" && sha256sum --quiet -c SHA256SUMS)
    cmp "$Q/session.py" "$K/step_B/online_b02/session.py"
    echo "Raw A01R"
    (cd "$W" && sha256sum --quiet -c RAW_SHA256SUMS)
    wc -l "$W/RAW_SHA256SUMS"
    echo PASS >"$G/raw.after"
    echo "Historical A/C and B01 source files"
    sha256sum --quiet -c "$BOUT/return/evidence/step_AC.sha256"
    grep '  step_B/cv_b01/' "$BOUT/return/evidence/step_B.sha256" |sha256sum --quiet -c -
    wc -l "$BOUT/return/evidence/step_AC.sha256"
    grep -c '  step_B/cv_b01/' "$BOUT/return/evidence/step_B.sha256"
    echo "B01 and C02 returns"
    (cd "$OLD/return" && sha256sum --quiet -c SHA256SUMS)
    (cd "$BOUT/return" && sha256sum --quiet -c SHA256SUMS)
    echo "Static syntax and runtime exports"
    for f in "$Q"/*.sh; do bash -n "$f"; done
    "$PY" -B - <<'PY'
import ast
from pathlib import Path
from step_B.online_b02.batch import LABELS
from step_B.online_b02.readback import seal
from step_C.online_c02.local import G,R,read,require,sha
from step_C.online_c02.validate import job_for
root=R/"step_B/online_b02"
for path in sorted(root.rglob("*.py")):
    ast.parse(path.read_text(), filename=str(path))
    print("syntax",path.name)
for rel, expected in read(G/"container.json")["bundle"].items():
    if rel.startswith("step_B/"):
        require(sha(R/rel)==expected,rel)
for label in LABELS:
    job=job_for(label)
    seal(job)
    p=job/"overlay/src/runtime/alpasim_runtime/events/step.py"
    require("seen.append(b02.box(actor" in p.read_text(),"runtime box export")
    print(label, "seal and live.box export OK")
PY
    df -h "$P"
    echo PASS
) >"$G/inventory.log" 2>&1
tail -9 "$G/inventory.log"
