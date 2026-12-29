#!/usr/bin/env bash
# Existing sessions and prior outputs stay read-only.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
PY="${PY:-${N:?official checkout}/.venv/bin/python}"
mode="${1:-test}"
case "$mode" in
  test) "$PY" -B -m unittest discover -s step_E/tests -v; exit 0 ;;
  check|smoke|full|sensitivity) ;;
  *) echo "Use test, check, smoke, full or sensitivity" >&2; exit 2 ;;
esac
BASE="${BASE:?archive root}"
: "${OUTPUT_ROOT:?Specify a new output root on the data disk}"
test -d "$BASE"
test ! -e "$OUTPUT_ROOT/$mode"
"$PY" -B -m step_E.stomp_e01.replay --base "$BASE" --out "$OUTPUT_ROOT/$mode" --mode "$mode"
case "$mode" in
  check) ;;
  full) "$PY" -B -m step_E.stomp_e01.review "$OUTPUT_ROOT/full" "$OUTPUT_ROOT/smoke" ;;
  *) "$PY" -B -m step_E.stomp_e01.review "$OUTPUT_ROOT/$mode" ;;
esac
