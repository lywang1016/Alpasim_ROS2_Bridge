#!/usr/bin/env bash

# Run unique AlpaSim scenes one at a time.
#
# Usage:
#   ./run_gt_dataset_streaming_all_unique.sh
#   ./run_gt_dataset_streaming_all_unique.sh 1 100

set -u
set -o pipefail

SCRIPT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")" &&
    pwd
)"

LOCAL_PATHS="${SCRIPT_DIR}/load_local_paths.sh"

if [[ ! -f "${LOCAL_PATHS}" ]]; then
    echo "Missing configuration file: ${LOCAL_PATHS}" >&2
    exit 1
fi

source "${LOCAL_PATHS}" || exit 1

: "${ALPASIM_ROOT:?ALPASIM_ROOT is not set}"
: "${HF_TOKEN:?HF_TOKEN is not set}"

MANIFEST_CSV="${ALPASIM_ROOT}/data/scenes/all_unique_scenes.csv"
DRIVER_ADDRESS="${ALPASIM_DRIVER_ADDRESS:-172.18.0.1:6789}"

START_INDEX="${1:-1}"
END_INDEX="${2:-999999999}"

if [[ ! -f "${MANIFEST_CSV}" ]]; then
    echo "CSV file does not exist: ${MANIFEST_CSV}" >&2
    exit 1
fi

if ! [[ "${START_INDEX}" =~ ^[0-9]+$ ]] ||
   ! [[ "${END_INDEX}" =~ ^[0-9]+$ ]]; then
    echo "START_INDEX and END_INDEX must be integers." >&2
    exit 1
fi

if (( START_INDEX < 1 || END_INDEX < START_INDEX )); then
    echo "Invalid index range: ${START_INDEX}..${END_INDEX}" >&2
    exit 1
fi

cd "${ALPASIM_ROOT}" || exit 1

SCENE_WORK_DIR=""

cleanup_scene() {
    if [[ -n "${SCENE_WORK_DIR}" ]] &&
       [[ "${SCENE_WORK_DIR}" == /tmp/alpasim-* ]] &&
       [[ -d "${SCENE_WORK_DIR}" ]]; then
        rm -rf -- "${SCENE_WORK_DIR}"
    fi

    SCENE_WORK_DIR=""
}

handle_signal() {
    echo
    echo "Interrupted. Cleaning temporary files." >&2
    cleanup_scene
    exit 130
}

trap cleanup_scene EXIT
trap handle_signal INT TERM

# Read only the index and scene_id columns from all_unique_scenes.csv.
mapfile -t SCENE_ROWS < <(
    python3 - \
        "${MANIFEST_CSV}" \
        "${START_INDEX}" \
        "${END_INDEX}" <<'PY'
import csv
import sys

csv_path = sys.argv[1]
start_index = int(sys.argv[2])
end_index = int(sys.argv[3])

with open(csv_path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    if reader.fieldnames is None:
        raise SystemExit("CSV file has no header")

    required_columns = {"index", "scene_id"}
    missing_columns = required_columns - set(reader.fieldnames)

    if missing_columns:
        raise SystemExit(
            f"CSV is missing columns: {sorted(missing_columns)}"
        )

    for row in reader:
        index = int(row["index"])
        scene_id = row["scene_id"].strip()

        if not (start_index <= index <= end_index):
            continue

        if not scene_id:
            raise SystemExit(
                f"Row {index} contains an empty scene_id"
            )

        if "\t" in scene_id or "\n" in scene_id:
            raise SystemExit(
                f"Row {index} contains an invalid scene_id"
            )

        print(f"{index}\t{scene_id}")
PY
)

if [[ "${#SCENE_ROWS[@]}" -eq 0 ]]; then
    echo \
        "No scenes found in range ${START_INDEX}..${END_INDEX}" \
        >&2
    exit 1
fi

TOTAL_SELECTED="${#SCENE_ROWS[@]}"
SUCCESS_COUNT=0
FAILED_SCENES=()

echo "Scene catalog: ${MANIFEST_CSV}"
echo "Driver address: ${DRIVER_ADDRESS}"
echo "Index range: ${START_INDEX}..${END_INDEX}"
echo "Selected scenes: ${TOTAL_SELECTED}"

BATCH_POSITION=0

for scene_row in "${SCENE_ROWS[@]}"; do
    BATCH_POSITION=$((BATCH_POSITION + 1))

    IFS=$'\t' read -r \
        manifest_index \
        scene_id \
        <<< "${scene_row}"

    cleanup_scene

    SCENE_WORK_DIR="$(
        mktemp -d "/tmp/alpasim-${manifest_index}-XXXXXX"
    )"

    SCENE_CACHE="${SCENE_WORK_DIR}/nre-artifacts"
    LOG_DIR="${SCENE_WORK_DIR}/wizard-log"
    HF_HOME_DIR="${SCENE_WORK_DIR}/huggingface"

    mkdir -p \
        "${SCENE_CACHE}" \
        "${LOG_DIR}" \
        "${HF_HOME_DIR}"

    echo
    echo "============================================================"
    echo "Scene: ${BATCH_POSITION}/${TOTAL_SELECTED}"
    echo "Index: ${manifest_index}"
    echo "Scene ID: ${scene_id}"
    echo "Temporary directory: ${SCENE_WORK_DIR}"
    echo "============================================================"

    # HF_TOKEN remains available, while downloaded artifacts are stored
    # temporarily and deleted after this scene.
    export HF_HOME="${HF_HOME_DIR}"

    uv run --project src/wizard alpasim_wizard \
        deploy=local \
        driver=manual \
        driver_source=external_static \
        topology=1gpu \
        wizard.log_dir="${LOG_DIR}" \
        "scenes.scene_ids=[\"${scene_id}\"]" \
        "scenes.scenes_csv=[\"${MANIFEST_CSV}\"]" \
        "scenes.suites_csv=[\"${MANIFEST_CSV}\"]" \
        scenes.scene_cache="${SCENE_CACHE}" \
        "wizard.external_services.driver=[\"${DRIVER_ADDRESS}\"]" \
        runtime.endpoints.renderer.n_concurrent_rollouts=1 \
        runtime.endpoints.driver.n_concurrent_rollouts=1 \
        runtime.endpoints.physics.n_concurrent_rollouts=1 \
        runtime.endpoints.controller.n_concurrent_rollouts=1 \
        runtime.simulation_config.n_rollouts=1 \
        runtime.simulation_config.n_sim_steps=200 \
        runtime.simulation_config.control_timestep_us=100000 \
        runtime.simulation_config.pose_reporting_interval_us=100000 \
        +runtime.simulation_config.realtime_factor=1.0 \
        'runtime.simulation_config.cameras=[{height:480,width:854,logical_id:camera_cross_left_120fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_front_wide_120fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_front_tele_30fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_cross_right_120fov,frame_interval_us:100000,shutter_duration_us:30000}]'

    STATUS=$?

    if [[ "${STATUS}" -eq 0 ]]; then
        echo "Scene completed successfully: ${scene_id}"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo \
            "Scene failed with status ${STATUS}: ${scene_id}" \
            >&2
        FAILED_SCENES+=(
            "${manifest_index}:${scene_id}:status_${STATUS}"
        )
    fi

    echo "Deleting temporary scene artifacts and caches"
    cleanup_scene
done

echo
echo "============================================================"
echo "Batch finished"
echo "Selected scenes: ${TOTAL_SELECTED}"
echo "Successful scenes: ${SUCCESS_COUNT}"
echo "Failed scenes: ${#FAILED_SCENES[@]}"
echo "============================================================"

if [[ "${#FAILED_SCENES[@]}" -gt 0 ]]; then
    echo "Failed scene records:" >&2
    printf '  %s\n' "${FAILED_SCENES[@]}" >&2
    exit 1
fi