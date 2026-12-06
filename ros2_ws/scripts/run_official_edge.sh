#!/usr/bin/env bash
# Run the public Edge driver on the same scene used by the ROS comparison.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd -P)"
official="${1:-$(dirname "$repo")/alpasim_official_edge}"
steps="${2:-60}"
scene="${3:-clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716}"
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || ! "$scene" =~ ^clipgt-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]; then
    echo "Usage: bash ros2_ws/scripts/run_official_edge.sh [official checkout] [steps] [clipgt UUID]" >&2
    exit 2
fi

if [[ ! -e "$official" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-tags --depth 1 https://github.com/NVlabs/alpasim.git "$official"
fi
cd "$official"
if [[ ! -f src/wizard/configs/exp/presets/alpamayo2_edge_public_2601.yaml ]]; then
    echo "The checkout at $PWD does not contain the official Edge preset." >&2
    exit 2
fi

# Use the same HF_HOME for this launch and the later ROS setup command.
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$hf_home" data/drivers runs
unset UV_PROJECT_ENVIRONMENT
uv sync --locked --inexact --extra wizard --extra driver --python /usr/bin/python3.12
uv run --no-sync --project src/grpc compile-protos

prefix="${scene:7:2}"
git lfs pull --include="data/nav/**/route_indices_$prefix.json,data/nav/**/route_indices.json"
run_dir="$(mktemp -d "$PWD/runs/official-edge.XXXXXX")"
echo "Official checkout: $PWD"
echo "Shared HF cache: $hf_home"
echo "Scene: $scene   Run: $run_dir"
exec uv run --no-sync alpasim_wizard \
    deploy=local topology=1gpu driver=alpamayo2_edge \
    +exp/presets=alpamayo2_edge_public_2601 \
    scenes.suite_ids=null "scenes.clip_ids=[\"$scene\"]" \
    runtime.simulation_config.n_rollouts=1 \
    "runtime.simulation_config.n_sim_steps=$steps" \
    "defines.hf_cache=$hf_home" "wizard.log_dir=$run_dir" eval.enabled=false
