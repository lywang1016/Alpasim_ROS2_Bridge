#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$R"
"$PY" -B -m step_B.online_b02.assemble
"$PY" -B -m step_B.online_b02.attempts
"$PY" -B -m step_B.online_b02.risks
"$PY" -B -m step_B.online_b02.road_detail
"$PY" -B -m step_B.online_b02.exposure combine
"$PY" -B -m step_B.online_b02.review "$O"
"$PY" -B -m step_B.online_b02.figures "$O"
"$PY" -B -m step_B.online_b02.appendix "$O"
