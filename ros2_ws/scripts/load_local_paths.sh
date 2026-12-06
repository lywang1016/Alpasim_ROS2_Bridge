#!/usr/bin/env bash

LOCAL_PATHS_SCRIPT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")" &&
    pwd
)"

# ROS 2 workspace defaults to the parent of this scripts directory.
export ALPASIM_ROS2_WS="${ALPASIM_ROS2_WS:-$(
    cd "${LOCAL_PATHS_SCRIPT_DIR}/.." &&
    pwd
)}"

# The AlpaSim checkout contains ros2_ws.
if [[ -z "${ALPASIM_ROOT:-}" ]]; then
    ALPASIM_CANDIDATE="${ALPASIM_ROS2_WS}/.."

    if [[ ! -d "${ALPASIM_CANDIDATE}" ]]; then
        echo "Cannot locate AlpaSim repository: ${ALPASIM_CANDIDATE}" >&2
        return 1
    fi

    export ALPASIM_ROOT="$(
        cd "${ALPASIM_CANDIDATE}" &&
        pwd
    )"
fi

export NUREC_DATA_ROOT="${NUREC_DATA_ROOT:-${HOME}/data/data_from_NuRec}"

unset LOCAL_PATHS_SCRIPT_DIR
unset ALPASIM_CANDIDATE
