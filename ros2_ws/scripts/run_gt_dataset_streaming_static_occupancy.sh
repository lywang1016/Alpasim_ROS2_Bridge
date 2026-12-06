#!/usr/bin/env bash
# Explicit-path GT collection. No load_local_paths.sh or exported path settings.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${script_dir}/run_gt_dataset_streaming_static_occupancy.py" "$@"
