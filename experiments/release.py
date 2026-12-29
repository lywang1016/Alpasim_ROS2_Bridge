"""AE01.1 immutable dispatch contract. Preview and executor consume the same rows."""

import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "step_A"), str(ROOT)]
import verify_release as contract
from a_pilot.common import digest, readj, require
from experiment import COMMON, LOCK, pin

from step_D.online_de05.protocol import MODE

SPEC, FORMAL, COLUMNS = contract.reference()
ACCESS = {
    "A": "原生 Edge 图像历史及 RECORDED 导航",
    "B": "当前及历史 21 帧恒速度外推",
    "C": "未来真值",
    "D": "当前及历史 21 帧恒速度外推",
    "E": "未来真值",
}
DEV = ROOT / "step_A/manifests/smoke_dev.csv"
SMOKE = contract.as_csv(DEV.read_bytes())
NATIVE = ROOT / "step_A/config/reference.lock.json"
METHODS = SPEC["groups"]
PROTOCOL = dict(
    schema=SPEC["schema"],
    native=SPEC["native_commit"],
    sdk=SPEC["model_sdk_commit"],
    sensor=COMMON["capture"],
    hook=COMMON["hooks"],
    model=SPEC["model_revision"],
    configs=COMMON["configs"],
    dt_us=100000,
    warmup_us=2200000,
    max_steps=199,
    horizon=64,
    K=6,
    seed="nonzero scene SHA32 (same across groups)",
    selector=SPEC["native_selector"],
    cutoff="clock_for; inclusive t*, last issued t*-dt",
    traffic="RECORDED + skip",
    fields=SPEC["fields_sha256"],
    score="0fceec9 scene_score; no safety buffer",
    repeats=1,
)
PROTOCOL_ID = pin(PROTOCOL)
RELEASE = readj(HERE / "release.lock.json")
DE06 = readj(HERE / "contract/de06.json")
PATCH = ROOT / "step_E/online_de06/bind.patch"
DE07 = readj(HERE / "contract/de07.json")
PROGRESS_PATCH = ROOT / "step_C/online_c02/progress_runtime.patch"


def generation(record):
    """Identify the deployment from the two independent method markers."""
    group = record["group"]
    if "final_version" in record:
        require(
            group in "DE" and record["final_version"] == DE06["version"],
            "final version",
        )
    if "progress_version" in record:
        require(
            record["progress_version"] == DE07["version"]
            and (group in "BC" or "final_version" in record),
            "progress version",
        )
        return "DE07"
    return "DE06" if "final_version" in record else "DE05"


def runtime_files(group, *, version="DE07"):
    require(version in ("DE05", "DE06", "DE07"), "unknown deployment")
    files = SPEC["de05_active_" + MODE[group]]
    if group in "DE" and version != "DE05":
        files = files | DE06["files"]
    if version == "DE07":
        files = files | DE07["files"]["DE" if group in "DE" else "BC"]
    return files


def check_sources():
    require(
        RELEASE["status"] == "RELEASE"
        and RELEASE["repeat"] == 1
        and RELEASE["native"] == SPEC["native_commit"]
        and RELEASE["manifest_sha256"] == contract.DIGEST
        and RELEASE["methods"] == METHODS
        and RELEASE["protocol"] == PROTOCOL
        and RELEASE["protocol_id"] == PROTOCOL_ID
        and RELEASE["max_attempts"] == 2
        and RELEASE["source_lock"] == SPEC["native_home_lock_sha256"],
        "Release lock drift",
    )
    for file, key in (
        (HERE / "contract/freeze.json", "config_digest"),
        (HERE / "contract/parameters.json", "parameters"),
        (HERE / "contract/overlays.json", "overlays"),
        (HERE / "sources.json", "deployment"),
        (HERE / "contract/de06.json", "de06"),
        (HERE / "contract/de07.json", "de07"),
        (DEV, "smoke"),
    ):
        require(digest(file) == RELEASE[key], "Release drift: " + key)
    for file, key in (
        ("protocol.json", "protocol"),
        ("native-hooks.patch", "hooks"),
        ("a_pilot/capture.py", "capture"),
    ):
        require(
            digest(ROOT / "step_A" / file) == COMMON[key], "Frozen native input: " + key
        )
    require(
        digest(NATIVE) == SPEC["native_home_lock_sha256"], "home provenance changed"
    )
    for k in (
        "scene_commits",
        "native_commit",
        "native_origin",
        "scene_dataset",
        "model_snapshot",
        "model_repo",
        "model_sdk_commit",
    ):
        require(LOCK[k] == SPEC[k], "native lock drift " + k)
    require(
        COMMON["images"] == SPEC["home_image_reference"]
        and COMMON["model"]["revision"] == SPEC["model_revision"]
        and COMMON["model"]["sdk_sha256"] == SPEC["home_sdk_sha256"],
        "image/model lock drift",
    )
    require(
        digest(DEV) == LOCK["manifest_sha256"][DEV.name]
        and len(SMOKE) == 2
        and not ({s["scene_id"] for s in SMOKE} & {s["scene_id"] for s in FORMAL}),
        "development overlap",
    )
    sources = readj(HERE / "sources.json")
    require(
        DE06["version"] == "DE06" and digest(PATCH) == DE06["patch"],
        "DE06 binding drift",
    )
    require(
        DE07["version"] == "xy_length_median_v1"
        and digest(PROGRESS_PATCH) == DE07["patch"],
        "DE07 progress drift",
    )
    for name, sha in DE06["files"].items():
        if name not in sources["D"]:
            require(digest(ROOT / name) == sha, "DE06 runtime drift " + name)
    for mode, mapping in sources.items():
        spec = SPEC["de05_active_" + mode]
        require(mapping.keys() == spec.keys(), "runtime file list")
        for key, src in mapping.items():
            sha = contract.sha(b"") if src == "@empty" else digest(ROOT / src)
            require(spec[key] == sha, "active source drift " + key)
    require(
        "step_C/online_c02/source.py" not in sources["D"]
        and "step_C/online_c02/source.py" in sources["E"],
        "world isolation",
    )


def head():
    return subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()


def clean():
    status = subprocess.check_output(
        [
            "git",
            "-C",
            ROOT,
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "experiments",
            *("step_" + k for k in METHODS),
        ],
        text=True,
    )
    require(
        not status,
        "Commit or isolate modified research files before running: " + status[:150],
    )
    return head()


def plan(group, mode, *, version="DE07"):
    check_sources()
    require(
        mode in ("SMOKE", "FORMAL", "SYNTHETIC") and group in METHODS, "dispatch mode"
    )
    world = "A" if group == "A" else MODE[group]
    method = METHODS[group]
    implementation = (
        runtime_files(group, version=version) if world != "A" else COMMON["model"]
    )
    method_id = pin([method, world, ACCESS[group], implementation, PROTOCOL_ID])
    rows = []
    for scene in SMOKE if mode == "SMOKE" else FORMAL:
        sid = scene["scene_id"]
        identity = dict(
            mode=mode,
            group=group,
            method=method,
            protocol_id=PROTOCOL_ID,
            method_id=method_id,
            **scene,
            asset_commit=SPEC["scene_commits"][scene["revision"]],
            start="AUTO",
            replicate=1,
        )
        # The driver treats zero as a request for a fresh random draw.
        if group in "DE" and version != "DE05":
            identity["final_version"] = DE06["version"]
        if group != "A" and version == "DE07":
            identity["progress_version"] = DE07["version"]
        seed = int(pin([sid, 1])[:8], 16) % (2**31 - 1) + 1
        rows.append(
            dict(
                **identity,
                seed=seed,
                key=pin(identity),
                input=ACCESS[group],
                world=world,
                entry="native_run.prepare + deploy.overlay + native_run.execute",
                parent_results="none",
            )
        )
    require(len({r["key"] for r in rows}) == len(rows), "duplicate claim")
    return rows


def preview(rows):
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
