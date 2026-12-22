"""Pinned public inventory and closed set of serial run identities."""

from collections import Counter
import csv
from contextlib import redirect_stdout
import sys
import hashlib
import json
from pathlib import Path
from a_pilot.common import digest, readj, require
from tools.check_inputs import check_manifest

ROOT = Path(__file__).resolve().parent
LOCK = readj(ROOT / "config/reference.lock.json")
PHASES = ("P1", "P2", "P3", "P4", "P5", "P6")
COMMON = LOCK["home_common"]
REV = COMMON["model"]["revision"]
SNAPSHOT = Path("hub/models--nvidia--Alpamayo2-Edge/snapshots") / REV
CONTAINER_MODEL = str(Path("/root/.cache/huggingface") / SNAPSHOT)
IMAGES = {"base": "alpasim-base:0.212.0", "renderer": "nvcr.io/nvidia/nre/nurec-ga:26.10.00"}


def pin(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_protocol(model):
    return {k: v for k, v in model.items() if k not in ("gpu", "device")}


def inventory():
    with redirect_stdout(sys.stderr):
        check_manifest(LOCK)
    for name, key in [
        ("protocol.json", "protocol"),
        ("native-hooks.patch", "hooks"),
        ("a_pilot/capture.py", "capture"),
    ]:
        require(digest(ROOT / name) == COMMON[key], "Frozen file changed: " + name)
    require(pin(COMMON) == LOCK["home_common_fingerprint"], "Home reference changed")

    def read(name):
        with (ROOT / "manifests" / (name + ".csv")).open(newline="") as f:
            return {row["scene_id"]: row for row in csv.DictReader(f)}

    return read("pai_curated_val_441"), read("edge_public_875"), read("smoke_dev")


def fingerprint():
    files = [f for path in [ROOT, ROOT / "tools", ROOT / "a_pilot"] for f in path.glob("*.py")]
    files.extend(
        ROOT / n
        for n in [
            "launch_one",
            "fetch_one",
            "protocol.json",
            "native-hooks.patch",
            "config/reference.lock.json",
            "docs/protocol.md",
        ]
    )
    return pin({str(f.relative_to(ROOT)): digest(f) for f in files})


def make_task(row, phase, rep, protocol, seed=0):
    identity = dict(
        method="A",
        protocol=protocol,
        scene_id=row["scene_id"],
        asset_uuid=row["uuid"],
        revision=row["revision"],
        start="AUTO",
        replicate_id=rep,
    )
    return dict(
        key=pin(identity),
        phase=phase,
        identity=identity,
        scene=row,
        commit=LOCK["scene_commits"][row["revision"]],
        requested_seed=seed,
        rollouts=1,
    )


def smoke(scene_id, seed=0):
    samples = inventory()[2]
    require(scene_id in samples, "Choose exactly one development scene from smoke_dev.csv")
    require(0 <= seed < 2**32, "Invalid seed")
    return make_task(samples[scene_id], "smoke", 1, fingerprint(), seed)


def plan(through):
    pai, edge, _ = inventory()
    phases = [
        pai,
        {k: v for k, v in edge.items() if k not in pai},
        edge,
        edge,
        {k: v for k, v in pai.items() if k not in edge},
    ]
    phases.append(phases[-1])
    protocol = fingerprint()
    tasks = []
    for name, rows, rep in zip(PHASES, phases, [1, 1, 2, 3, 2, 3], strict=True):
        tasks.extend(make_task(row, name, rep, protocol) for row in rows.values())
        if name == through:
            break
    require(len({t["key"] for t in tasks}) == len(tasks), "Duplicate global run key")
    body = dict(
        schema="A-formal-v1",
        protocol=protocol,
        through=through,
        reuse="same_record" if through != "P1" else "none",
        tasks=tasks,
    )
    return dict(**body, sha256=pin(body))


def frozen(path, phase):
    data = readj(path)
    require(
        data["through"] in PHASES
        and data == plan(data["through"])
        and pin({k: v for k, v in data.items() if k != "sha256"}) == data["sha256"],
        "Wrong plan, source or protocol",
    )
    require(any(t["phase"] == phase for t in data["tasks"]), "Phase not frozen")
    return data


def describe(tasks):
    return dict(
        tasks=len(tasks),
        unique_scenes=len({t["scene"]["scene_id"] for t in tasks}),
        by_release=dict(Counter(t["scene"]["revision"] for t in tasks)),
        per_process=1,
    )


def preview(task):
    row = task["scene"]
    return dict(
        **task,
        execution="preview",
        n_rollouts=1,
        cameras=6,
        exposures=22,
        k=6,
        future_points=64,
        dt_us=COMMON["dt"],
        warmup_us=COMMON["forced"],
        max_steps=COMMON["requested"],
        strategy=COMMON["strategy"],
        dtype="BF16",
        force_determinism=False,
        route="RECORDED",
        nav="v5_anonymized",
        asset=row["uuid"] + ".usdz",
        model=REV,
        map_and_render="pending",
    )
