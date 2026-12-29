"""Collect small proofs and code only. No Compose env, payload logs, images or model files."""

import difflib
import shutil
import subprocess

from .datasets import ALL, X
from .examples import example
from .local import (
    F,
    G,
    N,
    O,
    P,
    Path,
    R,
    U,
    W,
    a_job,
    layout,
    os,
    read,
    require,
    save,
    sha,
    write,
)
from .validate import job_for

L = Path(__file__).resolve().parent
T = Path(os.environ["T"])
D = Path(os.environ["D"])
H = L.parent / "offline_c01"
A = R / "step_A"
RT = "src/runtime/alpasim_runtime/"
EV = "src/eval/src/eval/"
CTRL = "src/controller/alpasim_controller/"


def inventory(p, allowed=None):
    return {
        str(f.relative_to(p)): sha(f)
        for f in sorted(p.rglob("*"))
        if f.is_file()
        and not f.is_symlink()
        and (allowed is None or f.suffix in allowed)
        and "__pycache__" not in f.parts
    }


def git(path, *parts):
    return subprocess.check_output(
        ["git", "-C", path, "--no-optional-locks", "-c", "lfs.storage=" + str(T / "lfs"), *parts],
        text=True,
    ).strip("\n")


def capture_status(p):
    return dict(
        root=p,
        commit=git(p, "rev-parse", "HEAD"),
        branch=git(p, "rev-parse", "--abbrev-ref", "HEAD"),
        changes=git(p, "status", "--porcelain").splitlines(),
    )


def copy_to(src, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, target)


def provenance(label, official, old):
    a = label.startswith("A-")
    run = label.split("-")[1]
    job = a_job(run) if a else job_for(label)
    raw = layout(job / "native")
    meta = read(job / "trace/evidence.json")
    setup = read(job / "setup/verified.json")
    require(
        meta["active_source"] == official["commit"] and sha(raw["asl"]) == meta["asl_sha256"],
        "native origin",
    )
    keys = [
        "asl_sha256",
        "active_source",
        "asset_sha256",
        "asset_version",
        "log_clip_id",
        "seed_policy",
        "traffic_mode",
        "control_model",
        "model",
        "container_images",
        "ego_aabb",
        "rig_to_box",
        "clock",
    ]
    out = {k: meta[k] for k in keys}
    out.update(
        job=job,
        session=raw["asl"].parent.name,
        asl=raw["asl"],
        requested_seed=setup["requested_seed"],
        yaml={name: sha(job / "native" / name) for name in setup["configs"]},
        config_files=setup["configs"],
        metrics_sha256=sha(raw["parquet"]),
        summary_sha256=sha(raw["summary"]),
        captured_sha256=sha(job / "trace/evidence.json"),
        original_asl_end=read(X / "eval" / label / "result.json")["old_end_us"],
    )
    require(out["yaml"] == out["config_files"], "on disk config")
    del out["config_files"]
    if a:
        out["binding_sha256"] = sha(job / "binding.json")
        return out
    m = read(job / "setup/containers.json")
    overlay = setup["overlays"]
    require(setup["extension"] == inventory(job / "extension"), "runtime module drift")
    require(m["exit_code"] == 0 and m["images"] == out["container_images"], "container evidence")
    for rel, (src, patched) in overlay.items():
        svc = (
            "controller-0"
            if rel.startswith(CTRL)
            else "runtime-0"
            if rel.startswith(RT)
            else "driver-0"
        )
        path = job / "overlay" / rel
        require(
            sha(path) == patched
            and sha(N / rel) == src
            and m["mounts"][svc]["/repo/" + rel] == [str(path), False],
            ("overlay", rel),
        )
    require(m["mounts"]["runtime-0"]["/opt/c02"] == [str(job / "extension"), False], "runtime mount")
    require(sha(job / "setup/compose-a.yaml") == setup["compose_sha256"], "compose drift")
    require(sha(job / "extension/span.so") == sha(T / "span.so"), "kernel")
    for file in (job / "extension").rglob("*.py"):
        ref = (
            L / file.name
            if file.parent.name == "online_c02"
            else (H / file.name if (H / file.name).exists() else H / "Trajectory_Score_v1" / file.name)
        )
        require(sha(ref) == sha(file), ("runtime differs from sealed source", file))
    req = read(job / "request.json")
    out.update(
        config_before_retry_zero=sha(job / "setup/original-user.yaml"),
        control_unchanged=True,
        project=setup["project"],
        wizard_argv=read(job / "setup/wizard-args.json"),
        command=[
            "docker",
            "compose",
            "-p",
            setup["project"],
            "-f",
            str(job / "setup/compose-a.yaml"),
            "up",
            "--no-build",
            "--pull",
            "never",
            "--exit-code-from",
            "runtime-0",
        ],
        compose_sha256=setup["compose_sha256"],
        containers_sha256=sha(job / "setup/containers.json"),
        mounts_read_only_verified=True,
        overlay_source_and_copy_sha256=overlay,
        extension=setup["extension"],
        seed_bound=req["seed"],
        trace_sha256={str(p.name): sha(p) for p in (job / "trace").glob("*.jsonl")},
        live_sha256={
            name: sha(job / "live" / name)
            for name in ["start.json", "choices.jsonl", "sent.jsonl", "done.jsonl"]
        },
        startup=read(job / "finished.json"),
        gate=read(P / "reviews" / label / "gate.json"),
    )
    require(out["seed_bound"] == old[run]["seed_policy"]["random_seed"], "seed mismatch")
    return out


def stage():
    tests = O / "tests"
    tests.mkdir(exist_ok=True)
    for name in (
        "history/clock.csv",
        "history/fork.csv",
        "history/PASS.json",
        "core.log",
        "cache.log",
        "time.log",
        "span.log",
        "container.log",
        "raw.before",
        "raw.after",
        "bridge.pre",
    ):
        copy_to(G / name, tests / Path(name).name)
    for name in ("tracks.csv", "wide_spacings.csv"):
        copy_to(G / name, O / name)
    for name in (
        "extended.log",
        "extended-final.log",
        "rechecked1.log",
        "rechecked2.log",
        "rechecked-S1c.log",
        "rechecked3.log",
        "S5-edge.log",
        "quality.log",
        "camera.log",
        "summary.log",
        "host_after.log",
        "sealA.log",
        "prerecheck.log",
        "history.log",
        "history.time",
        "knots.log",
        "gate-shadow-S2.log",
        "gate-shadow-S2-2.log",
        "gate-C-S2.log",
        "remaining.log",
    ):
        copy_to(T / name, tests / name)
    sealed = D / "independent/gate/history"
    require(inventory(sealed) == inventory(G / "history"), "independent history")
    save(tests / "second_history.json", dict(equal=True, sha256=inventory(sealed)))
    for p in (D / "independent/gate").glob("*.log"):
        copy_to(p, tests / "rebuild" / p.name)
    code = O / "code/step_C"
    copy_to(L.parent / "README.md", code / "README.md")
    for f in L.rglob("*"):
        if f.is_file() and f.suffix in (".md", ".sh", ".py"):
            copy_to(f, code / L.name / f.relative_to(L))
    for name in (
        "common.py",
        "span.cpp",
        "grid.py",
        "Trajectory_Score_v1/scoring.py",
        "Trajectory_Score_v1/dynamics.py",
        "Trajectory_Score_v1/progress_score.py",
    ):
        copy_to(H / name, code / H.name / name)
    for name in ("REPRODUCE.md", "source_trace.md", "TABLES.md"):
        copy_to(L / name, O / name)
    changed = "".join(
        difflib.unified_diff(
            (G / "launch.s2.py").read_text().splitlines(True),
            (L / "launch.py").read_text().splitlines(True),
            fromfile="S2/launch.py",
            tofile="current/launch.py",
        )
    )
    (tests / "launch_seed.diff").write_text(changed)
    official = capture_status(N)
    bridge = capture_status(R)
    require(not official["changes"], "native working tree")
    bridge["initial"] = (G / "bridge.pre").read_text().splitlines()
    require(
        set(bridge["changes"]) - set(bridge["initial"]) == {"?? step_C/online_c02/"}
        and not set(bridge["initial"]) - set(bridge["changes"]),
        "bridge changes",
    )
    base = F / "return/code/step_C/offline_c01"
    require(inventory(H) == inventory(base), "C01 changed")
    host = read(G / "host.json")
    host["device"].pop("uuid", None)
    after = read(D / "independent/gate/host.json")
    require(all(after[k] == host[k] for k in ("deps", "images", "weights")), "host drift")
    host["after_device_free_mib"] = after["device"]["memory.free"]
    orig = Path(os.environ["HANDOFF_ZIP"])
    refs = [
        RT + p
        for p in (
            "unbound_rollout.py",
            "events/base.py",
            "events/policy.py",
            "events/physics.py",
            "events/step.py",
            "services/traffic_service.py",
            "services/driver_service.py",
            "services/controller_service.py",
            "events/controller.py",
            "event_loop.py",
            "daemon/engine.py",
        )
    ]
    refs.extend(
        EV + p
        for p in (
            "data.py",
            "runtime_evaluator.py",
            "scenario_evaluator.py",
            "accumulator.py",
            "aggregation/main.py",
            "aggregation/processing.py",
            "aggregation/scene_score.py",
            "scorers/ground_truth.py",
            "scorers/collision.py",
            "scorers/offroad.py",
            "scorers/candidate_trajectory.py",
        )
    )
    refs.extend(
        [
            CTRL + "system.py",
            CTRL + "system_manager.py",
            "src/utils/alpasim_utils/scenario.py",
            "src/utils/alpasim_utils/artifact.py",
        ]
    )
    info = dict(
        official=official,
        bridge=bridge,
        host=host,
        sources=dict(
            A01R=W,
            C01=F,
            USDZ=U,
            output=P,
            handoff_sha256=sha(orig),
            C01_zip_sha256=sha(F / "C01_A01R_Return.zip"),
            C01_lock_sha256=sha(F / "result/lock.json"),
            A01R_manifest=sha(W / "RAW_SHA256SUMS"),
            A01R_entries=len((W / "RAW_SHA256SUMS").read_text().splitlines()),
            A01R_network_helper=sha(W / "analysis_01/reproduce/tools/collect.py"),
            a_plan=sha(W / "audit/rerun_plan.csv"),
        ),
        active_files=dict(
            official={rel: sha(N / rel) for rel in refs},
            A=inventory(A, {".py", ".patch"}),
            C01=inventory(H),
            C02=inventory(L, {".py", ".md", ".sh"}),
        ),
        commands=[
            "bash check_local.sh",
            "python -B -m step_C.online_c02.knots",
            "python -B -m step_C.online_c02.launch shadow-S2",
            "python -B -m step_C.online_c02.validate shadow-S2",
            "python -B -m step_C.online_c02.launch C-S2",
            "python -B -m step_C.online_c02.validate C-S2",
            "python -B -m step_C.online_c02.batch C-S4 C-S5 C-S1c C-S3",
        ],
        postprocess="REPRODUCE.md, sections 2–5",
        sessions={},
    )
    old = {}
    for label in ALL:
        a = label.startswith("A-")
        item = provenance(label, official, old)
        info["sessions"][label] = item
        if a:
            old[label.split("-")[1]] = item
        else:
            example(label)
            copy_to(P / "reviews" / label / "gate.json", tests / "gates" / (label + ".json"))
            tag = label if label in ("shadow-S2", "C-S2") else "launch-" + label
            for suffix in (".time", ".log"):
                copy_to(T / (tag + suffix), tests / "jobs" / (label + suffix))
            if tag != label:
                copy_to(T / ("validate-" + label + ".log"), tests / "gates" / (label + ".log"))
        copy_to(X / "eval" / label / "checks.json", tests / "evaluation" / (label + ".json"))
    telemetry = []
    for label, item in info["sessions"].items():
        job = item["job"]
        logs = list((job / "native").rglob("metrics_plot_error.txt"))
        readings = (job / "gpu.csv").read_text().splitlines()
        lines = [
            (i, line)
            for i, line in enumerate((job / "launch.log").read_text(errors="replace").splitlines(), 1)
            if "Telemetry plot generation failed:" in line
        ]
        telemetry.append(
            dict(
                label=label,
                warning_count=len(lines),
                plot_error=logs[0].read_text().strip() if logs else None,
                launch_warning_line=lines[0][0] if lines else None,
                GPU_samples=len(readings),
                native_failed=read(layout(job / "native")["summary"])["n_failed_rollouts"],
                metrics_parquet=layout(job / "native")["parquet"].stat().st_size,
            )
        )
        if label.startswith("A-"):
            continue
        here = P / "reviews" / label
        mirror = D / "independent/p/reviews" / label
        require(inventory(here) == inventory(mirror), ("external readback mismatch", label))
        item["review_hashes"] = inventory(here)
        item["second_readback_identical"] = True
    write(tests / "telemetry.csv", telemetry)
    save(O / "provenance.json", info)
    print("source and mount inventory verified", len(info["sessions"]))


if __name__ == "__main__":
    stage()
