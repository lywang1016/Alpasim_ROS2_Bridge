"""Archive small reproducibility evidence without bundling simulator payloads or credentials."""

import difflib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from step_C.online_c02.local import (
    F,
    G,
    N,
    O,
    P,
    R,
    W,
    read,
    require,
    rows,
    save,
    sha,
    write,
)
from step_C.online_c02.validate import job_for

from .batch import LABELS

OLD = Path(os.environ["OLD"])
BOUT = Path(os.environ["BOUT"])
T = Path(os.environ["T"])
K = Path(os.environ["K"])
Z = Path(os.environ["Z"])
TEST = O / "tests"
CODE = O / "code"


def copy(src, dst):
    require(src.is_file() and not src.is_symlink(), str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    require(sha(src) == sha(dst), str(dst))


def files(root):
    return sorted(x for x in root.rglob("*") if x.is_file() and not x.is_symlink())


def code():
    # Source / read-only fixtures used on the host. The online tree is built separately.
    for folder in (
        "step_B/online_b02",
        "step_B/cv_b01",
        "step_A",
        "step_C/offline_c01",
        "step_C/online_c02",
    ):
        for p in files(R / folder):
            rel = p.relative_to(R)
            if folder == "step_C/online_c02" and p.name == "ship.py":
                continue
            if p.suffix in (".py", ".cpp", ".patch", ".sh") or (
                (folder.startswith("step_B") and p.suffix in (".csv", ".md"))
                or str(rel)
                in ("step_A/protocol.json", "step_A/config/reference.lock.json")
            ):
                copy(p, CODE / rel)
    for rel in (
        "step_B/README.md",
        "step_B/docs/DEVELOPMENT.md",
        "step_A/docs/protocol.md",
    ):
        copy(R / rel, CODE / rel)
    for rel in ("fresh.py", "rerun_plan.csv", "tools/preflight.py", "tools/collect.py"):
        copy(Z / rel, CODE / "A01R_adapter" / rel)
    for line in (K / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        require(sha(K / rel) == digest, "handoff drift")
        copy(K / rel, O / "handoff" / rel)
    copy(K / "SHA256SUMS", O / "handoff/SHA256SUMS")
    for p in ("source_trace.md", "REPRODUCE.md", "TABLES.md"):
        copy(R / "step_B/online_b02" / p, O / p)
    changes = []
    for p in files(R / "step_B/online_b02") + [
        R / "step_B/README.md",
        R / "step_B/docs/DEVELOPMENT.md",
    ]:
        if p.suffix not in (".py", ".md", ".sh"):
            continue
        name = p.relative_to(R)
        baseline = K / name
        changes.append(
            dict(
                file=name,
                sha256=sha(p),
                supplied_identical=baseline.exists() and sha(p) == sha(baseline),
                role="entry/document"
                if p.suffix == ".md"
                else "new module under step_B",
            )
        )
    write(O / "changed_files.csv", changes)


def versions():
    for f in (
        "bridge.before",
        "bridge.after",
        "official.before",
        "official.after",
        "raw.before",
        "raw.after",
        "inventory.log",
    ):
        if (G / f).exists():
            copy(G / f, TEST / f)
    for p in files(G):
        if p.suffix in (".json", ".log", ".csv", ".sha256"):
            copy(p, TEST / p.relative_to(G))
    for p in T.iterdir():
        if p.suffix in (".log", ".time"):
            copy(p, TEST / "process" / p.name)
    for name in ("step_AC", "step_B"):
        copy(
            BOUT / "return/evidence" / (name + ".sha256"),
            TEST / ("B01_" + name + ".sha256"),
        )
    refs = [
        Path(os.environ["ZIP"]),
        W / "RAW_SHA256SUMS",
        W / "raw/jobs.csv",
        W / "audit/rerun_plan.csv",
        F / "result/lock.json",
        BOUT / "B01_CV_BEV_Return.zip",
        BOUT / "forecast/sealed.json",
        OLD / "C02_Online_BEV_Return.zip",
        OLD / "return/SHA256SUMS",
    ]
    refs += [
        F / "cache" / (run + ".npz") for run in ("S1c", "S2", "S3", "S4", "S5", "R1")
    ]
    refs += [
        OLD / "return" / (stem + ".csv")
        for stem in (
            "choices",
            "clocks",
            "scores",
            "outcomes",
            "costs",
            "geometry",
            "controls",
            "events",
            "diagnostics",
            "motion",
            "contacts",
            "replay_check",
            "coverage",
        )
    ]
    write(
        O / "inputs.csv",
        [dict(file=p, bytes=p.stat().st_size, sha256=sha(p)) for p in refs],
    )

    def rev(root):
        return subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()

    save(
        O / "provenance.json",
        dict(
            task="B02",
            batch=P.name,
            storage=P,
            archive="B02_Closed_Loop_Return.zip",
            timezone="Asia/Hong_Kong",
            order=LABELS,
            bridge=R,
            bridge_head=rev(R),
            native=N,
            native_head=rev(N),
            host=read(G / "host.json"),
            container=read(G / "container.json"),
            A01R=W,
            C01=F,
            B01=BOUT,
            C02=OLD,
            kit_sha256=sha(Path(os.environ["ZIP"])),
            gpu="single GPU, home development only",
            compiler=subprocess.check_output(
                ["g++", "--version"], text=True
            ).splitlines()[0],
            native_source_clean=not subprocess.check_output(
                [
                    "git",
                    "-C",
                    N,
                    "-c",
                    "lfs.storage=" + str(T / "lfs"),
                    "status",
                    "--porcelain",
                ]
            ).strip(),
        ),
    )


def inventory():
    rows_out = []
    markers = []
    for job in sorted((P / "runs").glob("*/run-*")):
        for log in ("launch.log", "compose_resume.log"):
            path = job / log
            if not path.exists():
                continue
            for line, message in enumerate(path.read_text().splitlines(), 1):
                if any(
                    token in message
                    for token in (
                        "Max error in cubic spline approximation",
                        "Telemetry plot generation failed",
                        "Session COMPLETED:",
                        "Rollout FAILED:",
                    )
                ):
                    markers.append(
                        dict(
                            label=job.parent.name,
                            job=job.name,
                            log=log,
                            line=line,
                            message=message.strip(),
                        )
                    )
    write(TEST / "native_markers.csv", markers)
    for folder in ("runs", "reviews"):
        for p in sorted((P / folder).rglob("*")):
            if p.is_symlink():
                kind = "link"
                target = os.readlink(p)
                value = None
                size = p.lstat().st_size
            elif p.is_file():
                kind = "file"
                target = None
                value = sha(p)
                size = p.stat().st_size
            else:
                continue
            rows_out.append(
                dict(
                    label=p.relative_to(P).parts[1],
                    path=p.relative_to(P),
                    kind=kind,
                    bytes=size,
                    sha256=value,
                    link=target,
                )
            )
    write(O / "local_files.csv", rows_out)
    print(
        "Raw local inventory",
        len(rows_out),
        "files and links",
        sum(z["bytes"] for z in rows_out if z["kind"] == "file"),
        "bytes",
    )
    return {str(p["path"]): p["sha256"] for p in rows_out}


def session(label, local):
    job = job_for(label)
    proof = P / "reviews" / label / "gate.json"
    gate = read(proof)
    require(
        gate["status"] == "PASS" and gate["seal"] == sha(job / "sealed.json"),
        "gate digest",
    )
    sealed = read(job / "sealed.json")
    for name, value in sealed.items():
        require(local[str((job / name).relative_to(P))] == value, "post-seal drift")
    dest = TEST / label
    copy(proof, dest / "gate.json")
    decisions = rows(proof.parent / "choices.csv")
    controls = rows(proof.parent / "controls.csv")
    max_text_difference = 0.0
    for i, (decision, control) in enumerate(
        zip(decisions[1:], controls[:-1], strict=True), 1
    ):
        with np.load(job / "live" / f"choice_{i:03d}.npz", allow_pickle=False) as z:
            rig = z["rig"]
        require(rig.dtype == np.float32, "wire precision")
        coords = np.array(
            [float(decision[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
        )
        nxt = np.array([float(control["next_" + k]) for k in "xyz"])
        np.testing.assert_array_equal(rig, coords.astype(np.float32))
        np.testing.assert_array_equal(rig[:3], nxt)
        max_text_difference = max(
            max_text_difference, float(np.max(abs(coords[:3] - nxt)))
        )
    save(
        dest / "next_pose.json",
        dict(
            session=gate["session"],
            pairs=len(decisions) - 1,
            wire_dtype="float32",
            max_decimal_delta_m=max_text_difference,
            position_mismatches=0,
        ),
    )
    for name in (
        "sealed.json",
        "finished.json",
        "live/start.json",
        "live/complete.json",
        "gpu.csv",
        "occupancy.csv",
    ):
        copy(job / name, dest / name)
    if (job / "recovery.json").exists():
        for name in ("recovery.json", "resume.csv", "occupancy_resume.csv"):
            copy(job / name, dest / name)
    settings = read(job / "setup/verified.json")
    witness = read(job / "setup/containers.json")
    require(witness["exit_code"] == 0, "native exit")
    save(
        dest / "runtime.json",
        dict(
            binding={
                k: settings[k]
                for k in (
                    "asset_sha256",
                    "requested_seed",
                    "source_revision",
                    "configs",
                    "project",
                    "mode",
                    "patch_sha256",
                    "overlays",
                    "capture_sha256",
                    "extension",
                    "compose_sha256",
                )
            },
            images=witness["images"],
            runtime_mounts=witness["mounts"]["runtime-0"],
            exit_code=witness["exit_code"],
        ),
    )
    trace = read(job / "trace/evidence.json")
    save(
        dest / "settings.json",
        {
            k: trace[k]
            for k in (
                "seed_policy",
                "asset_version",
                "model_revision",
                "traffic_mode",
                "sensor_config",
                "ego_aabb",
                "rig_to_box",
                "clock",
                "asset_sha256",
                "asl_sha256",
                "active_source",
                "control_model",
                "driver_config",
                "compose_wall_s",
            )
        },
    )
    for rel, hash_ in settings["configs"].items():
        p = job / "native" / rel
        require(sha(p) == hash_, "config changed " + rel)
        copy(p, dest / "config" / rel)
    edits = []
    for rel, (old, new) in sorted(settings["overlays"].items()):
        p = job / "overlay" / rel
        require(sha(N / rel) == old and sha(p) == new, ("official/overlay", rel))
        other = job_for(LABELS[0]) / "overlay" / rel
        require(sha(other) == new, ("unexpected job-specific source", rel))
        edits.extend(
            difflib.unified_diff(
                (N / rel).read_text().splitlines(True),
                p.read_text().splitlines(True),
                fromfile="a/" + rel,
                tofile="b/" + rel,
            )
        )
    if label == LABELS[0]:
        (CODE / "native_overlay.patch").write_text("".join(edits))
        for p in files(job / "extension"):
            if p.suffix != ".so":
                copy(p, CODE / "runtime_only" / p.relative_to(job / "extension"))
    print(
        label,
        len(sealed),
        "sealed files",
        gate["nodes"],
        "nodes",
        len(settings["overlays"]),
        "runtime overlays",
    )


def run():
    code()
    versions()
    local = inventory()
    for label in LABELS:
        session(label, local)
    require(len(rows(O / "clocks.csv")) == 16, "incomplete analysis")


if __name__ == "__main__":
    run()
