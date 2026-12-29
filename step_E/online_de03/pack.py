"""Build a portable DE03 evidence set, unpack it to a fresh directory, verify and hash."""

from datetime import datetime
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

from step_C.online_c02.local import O, P, R, G, N, read, require, save, sha, rows, write
from .tables import KIT, HIST, RESULT, X, assemble
from .batch import ORDER
from .figures import plot

T = Path(os.environ["T"])
CODE = O / "code"


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha(dst) == sha(src):
        return
    shutil.copyfile(src, dst)


def subset(src, dst, extensions):
    for file in src.rglob("*"):
        if (
            file.is_file()
            and not file.is_symlink()
            and file.suffix in extensions
            and file.name not in ("ship.py", "verify_return.py")
            and "__pycache__" not in file.parts
        ):
            copy(file, dst / file.relative_to(src))


def inventory():
    index = []
    runs = []
    exits = []
    unknown = []
    for job in sorted((P / "runs").glob("*/run-*")):
        label = job.parent.name
        if not (job / "request.json").exists():
            continue
        seed = read(job / "request.json")["seed"]
        finished = (job / "finished.json").exists()
        source = (
            job / "sealed.json"
            if finished
            else P / "reviews" / label / job.name / "stop_seal.json"
        )
        seal = read(source) if source.exists() else {}
        if not finished and seal:
            audit = G / "technical" / job.name
            if (audit / "prefix.json").exists():
                proof = read(audit / "prefix.json")
                failure = read(audit / "failure.json")
                require(
                    proof["seal"] == sha(source)
                    and failure["published"] == proof["exact"]
                    and failure["session"] == proof["session"],
                    "map error prefix",
                )
                folder = O / "attempts" / label / job.name
                subset(audit, folder, {".json", ".csv", ".npz", ".log"})
                for file in (
                    source,
                    job / "live/start.json",
                    job / "setup/verified.json",
                    job / "setup/compose-a.yaml",
                ):
                    copy(file, folder / file.name)
                sdk = []
                for file in sorted(
                    (job / "trace").glob("sdk_*.npz"),
                    key=lambda f: int(f.stem.split("_")[1]),
                ):
                    with np.load(file, allow_pickle=False) as z:
                        sdk.append((int(file.stem.split("_")[1]), z["xyz"], z["rot"]))
                require(len(sdk) == proof["sdk_nodes"], "unscored SDK")
                np.savez_compressed(
                    folder / "sdk.npz",
                    t0=[r[0] for r in sdk],
                    xyz=np.stack([r[1] for r in sdk]),
                    rot=np.stack([r[2] for r in sdk]),
                )
                current = read(job / "setup/verified.json")
                later = [
                    v
                    for v in job.parent.glob("run-*/request.json")
                    if v.parent.name > job.name
                ]
                changed = []
                for file in later:
                    retry = read(file.parent / "setup/verified.json")
                    changed = sorted(
                        k for k in set(current) | set(retry) if current[k] != retry[k]
                    )
                    require(
                        read(file) == read(job / "request.json")
                        and set(changed) <= {"project", "compose_sha256"},
                        "retry drift",
                    )
                events = rows(audit / "events.csv")
                unknown.append(
                    dict(
                        **proof,
                        step=failure["step"],
                        t0_us=failure["t0_us"],
                        actual_seed=seed,
                        unknown_road=failure["unknown_road"],
                        unknown_obstacle=failure["unknown_obstacle"],
                        peak_anchor_m=max(failure["peak_anchor_m"]),
                        unscored_edge=failure["edge"],
                        new_attempts=len(later),
                        settings_diff="|".join(changed),
                        actual_collision_frames=sum(
                            float(v["collision_any"]) > 0 for v in events
                        ),
                        actual_offroad_frames=sum(
                            float(v["offroad"]) > 0 for v in events
                        ),
                        raw_MB=sum((job / k).stat().st_size for k in seal) / 1e6,
                    )
                )
            else:
                require(
                    sha(source) == read(P / "reviews" / label / "gate.json")["seal"],
                    "modified stop index",
                )
        sid = (
            read(job / "live/start.json")["scope"]["session"]
            if (job / "live/start.json").exists()
            else None
        )
        runs.append(
            dict(
                label=label,
                attempt=job.name,
                seed=seed,
                session=sid,
                path=job,
                finished=int(finished),
                begin=datetime.fromtimestamp(int(job.name.split("-")[1]) / 1e9)
                .astimezone()
                .isoformat(),
                end=datetime.fromtimestamp((job / "finished.json").stat().st_mtime)
                .astimezone()
                .isoformat()
                if finished
                else None,
                choices=sum(1 for _ in (job / "live/choices.jsonl").open())
                if (job / "live/choices.jsonl").exists()
                else 0,
            )
        )
        if (job / "launch.log").exists():
            for service, rc in re.findall(
                r"([\w-]+) exited with code (\d+)",
                (job / "launch.log").read_text(errors="replace"),
            ):
                exits.append(
                    dict(label=label, attempt=job.name, service=service, exit_code=rc)
                )
        for f in sorted(job.rglob("*")):
            if not f.is_file() or f.is_symlink() or ".usdz" in f.name:
                continue
            rel = f.relative_to(job)
            h = sha(f)
            if seal and rel.name not in ("sealed.json", "finished.json"):
                require(seal[str(rel)] == h, ("invalid local source", label, rel))
            index.append(
                dict(
                    label=label,
                    attempt=job.name,
                    session=sid,
                    path=f.relative_to(P),
                    bytes=f.stat().st_size,
                    sha256=h,
                )
            )
        if not finished or (job / "live/no_output.json").exists():
            for pattern in (
                "request.json",
                "live/no_output.json",
                "live/choices.jsonl",
                "live/*fault*.json",
                "launch.log",
            ):
                for file in job.glob(pattern):
                    if file.name == "launch.log":
                        dst = O / "attempts" / label / job.name / "traceback.txt"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(file.read_text(errors="replace")[-10000:])
                    else:
                        copy(
                            file,
                            O / "attempts" / label / job.name / file.relative_to(job),
                        )
    if unknown:
        write(RESULT / "technical.csv", unknown)
    write(RESULT / "raw_index.csv", index)
    write(RESULT / "runs.csv", runs)
    write(RESULT / "container_exit.csv", exits)
    return runs


def provenance():
    CODE.mkdir(parents=True, exist_ok=True)
    for group in ("D", "E"):
        sub = Path("step_" + group)
        copy(R / sub / "README.md", CODE / sub / "README.md")
        subset(
            R / sub / "online_de03", CODE / sub / "online_de03", {".py", ".sh", ".md"}
        )
    for part in (
        "step_E/st_e02",
        "step_E/stomp_r2",
        "step_E/stomp_e01",
        "step_E/path_cost",
        "step_B/cv_b01",
        "step_B/online_b02",
        "step_C/online_c02",
        "step_C/offline_c01",
    ):
        subset(
            R / part, CODE / part, {".py", ".cpp", ".json", ".toml", ".patch", ".sh"}
        )
    for part in ("a_pilot", "config", "tools"):
        subset(R / "step_A" / part, CODE / "step_A" / part, {".py", ".json"})
    for file in (
        "assets.py",
        "native_run.py",
        "experiment.py",
        "environment.py",
        "native-hooks.patch",
        "geometry_support.py",
    ):
        copy(R / "step_A" / file, CODE / "step_A" / file)
    subset(Path(os.environ["HIST"]) / "tools", CODE / "archive_tools", {".py"})
    copy(Path(os.environ["HIST"]) / "fresh.py", CODE / "archive_tools" / "fresh.py")
    for part in (
        "check.sh",
        "check_kernel.sh",
        "README.md",
        "TASK_DE03.md",
        "SHA256SUMS",
    ):
        copy(KIT / part, CODE / "handoff" / part)
    (O / "verify.py").chmod(0o755)
    for k in (
        "check.log",
        "check_kernel.log",
        "existing2.log",
        "host.json",
        "host.log",
        "pre.status",
        "native.status",
        "prefix.log",
        "assets.log",
        "regression.log",
        "portable_negative.log",
        "post_tests.log",
        "receipt.log",
        "static.log",
        "weights.log",
        "bundle.log",
        "stage.log",
        "staged_core.log",
        "check_sources.log",
        "prior.sha256",
        "post_batch.log",
        "detail_batch.log",
        "detail_resume.log",
        "detail_exact.log",
        "delivery3.log",
        "transition.log",
        "assemble3.log",
        "portable.log",
    ):
        if (G / k).exists():
            copy(G / k, CODE / "checks" / k)
    for kind in ("motion", "contacts", "events", "costs"):
        copy(HIST / (kind + ".csv"), O / "reference" / (kind + ".csv"))
    for path in [
        *G.glob("stopped_events*.log"),
        *G.glob("detail_continue*.log"),
        *G.glob("post_continue*.log"),
    ]:
        copy(path, CODE / "checks" / path.name)
    copy(T / "core/sources.json", CODE / "checks/staged.json")
    for group in "ED":
        if (G / f"container_{group}.json").exists():
            copy(
                G / f"container_{group}.json",
                CODE / "checks" / f"container_{group}.json",
            )
    for folder in ("attempts", "log"):
        subset(P / folder, CODE / folder, {".json", ".log", ".txt"})
    for f in [*G.glob("map_retry*.log"), *G.glob("techprefix*.log")]:
        copy(f, CODE / "checks" / f.name)
    for f in X.glob("*.log"):
        if "-score-" in f.name or "-detail-" in f.name:
            copy(f, CODE / "post" / f.name)
    before = G / "prior.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", str(before)], cwd=R, check=True)
    for manifest, root in [
        ("baseline", R),
        ("r27", R),
        ("st_e02", R),
        ("score", Path(os.environ["S"])),
    ]:
        subprocess.run(
            [
                "sha256sum",
                "--quiet",
                "-c",
                str(KIT / "protocol" / (manifest + ".sha256")),
            ],
            cwd=root,
            check=True,
        )

    def git(root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True)

    final = git(N, "status", "--short")
    require(final == (G / "native.status").read_text(), "native working tree")
    (CODE / "checks/after.status").write_text(git(R, "status", "--short"))
    (CODE / "checks/native_after.status").write_text(final)
    baseline = [
        Path(os.environ["ZIP"]),
        HIST / "outcomes.csv",
        HIST / "costs.csv",
        HIST / "motion.csv",
        HIST / "choices.csv",
        HIST / "events.csv",
        HIST / "contacts.csv",
        Path(os.environ["E02"]) / "return/tables/gate.csv",
    ]
    for run in rows(KIT / "protocol/scenes.csv"):
        baseline.extend(
            [
                Path(os.environ["F"]) / "cache" / (run["run"] + ".npz"),
                Path(os.environ["U"]) / run["scene"],
            ]
        )
    write(
        RESULT / "inputs.csv",
        [dict(file=f, bytes=f.stat().st_size, sha256=sha(f)) for f in baseline],
    )
    save(
        CODE / "revision.json",
        dict(
            bridge=git(R, "rev-parse", "HEAD").strip(),
            native=git(N, "rev-parse", "HEAD").strip(),
            bridge_path=R,
            native_path=N,
            data=P,
            scratch=T,
            initial_tree_clean=not (G / "pre.status").stat().st_size,
            native_tree_unchanged=True,
            frozen_manifests=["baseline", "r27", "st_e02", "score"],
            python=sys.version,
            official_python=sys.executable,
            core_sha=sha(T / "e02.so"),
            grid_sha=sha(T / "span.so"),
        ),
    )
    used = set()
    for r in sorted(rows(RESULT / "sessions.csv"), key=lambda v: v["status"] != "PASS"):
        if r["status"] not in ("PASS", "NO_VALID_OUTPUT"):
            continue
        label = r["label"]
        job = Path(r["job"])
        mode = label[0]
        cfg = CODE / "config" / label
        for file in (
            "setup/compose-a.yaml",
            "setup/wizard-args.json",
            "native/driver-config.yaml",
            "native/eval-config.yaml",
            "native/controller-config.yaml",
            "native/trafficsim-config.yaml",
            "native/generated-user-config-0.yaml",
            "native/scene-manifest.yaml",
        ):
            copy(job / file, cfg / Path(file).name)
        for name in ("overlay", "extension"):
            dest = CODE / "active" / mode / name
            if mode not in used:
                subset(job / name, dest, {".cpp", ".py", ".so"})
            for file in (job / name).rglob("*"):
                if file.is_file():
                    require(
                        sha(file) == sha(dest / file.relative_to(job / name)),
                        ("copy drift", file),
                    )
        used.add(mode)
    for file in O.rglob("*"):
        if file.is_file() and file.suffix in (
            ".txt",
            ".json",
            ".yaml",
            ".log",
            ".py",
            ".sh",
            ".jsonl",
            ".md",
            ".csv",
        ):
            require(
                not re.search(
                    r"hf_[a-zA-Z0-9]{27,}|gh[pousr]_[a-zA-Z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
                    file.read_text(errors="replace"),
                ),
                ("secret-like content", file),
            )


def zip_and_check():
    files = [f for f in sorted(O.rglob("*")) if f.is_file() and f != O / "SHA256SUMS"]
    sums = O / "SHA256SUMS"
    sums.write_text(
        "".join(sha(f) + "  " + f.relative_to(O).as_posix() + "\n" for f in files)
    )
    target = P / "DE03_Closed_Loop_Return.zip"
    if target.exists():
        raise FileExistsError(target)
    tmp = T / "DE03_Closed_Loop_Return.zip"
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7
    ) as z:
        for f in [*files, sums]:
            z.write(f, f.relative_to(O))
    home = Path(tempfile.mkdtemp(prefix="unpacked-", dir=T))
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("PATH", "HOME", "LANG", "OPENBLAS_NUM_THREADS")
    }
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None, "CRC")
        z.extractall(home)
    with (P / "return_check.log").open("w") as log:
        for cmd in (
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"],
            [sys.executable, "-B", "verify.py"],
        ):
            print(cmd, file=log, flush=True)
            subprocess.run(
                cmd, cwd=home, check=True, env=env, stdout=log, stderr=subprocess.STDOUT
            )
    # Keep the input manifests, offline kernels and derived evidence outside temporary storage.
    analysis = P / "analysis"
    analysis.mkdir(exist_ok=True)
    for name in ("log", "jobs", "core", "bundleD", "bundleE", "DE03_Closed_Loop"):
        if (T / name).resolve() != (analysis / name).resolve():
            shutil.copytree(T / name, analysis / name, dirs_exist_ok=True)
    for name in ("e02.so", "span.so"):
        copy(T / name, analysis / name)
    (P / "scratch.txt").write_text(str(analysis) + "\n")
    for name in ("REPORT.md", "SUMMARY.json", "READBACK.txt", "REPRODUCE.md"):
        copy(O / name, analysis / name)
    shutil.copyfile(tmp, target)
    require(sha(tmp) == sha(target), "copy")
    target.with_suffix(".zip.sha256").write_text(
        sha(target) + "  " + target.name + "\n"
    )
    print(target, target.stat().st_size, sha(target), "fresh", home, flush=True)


def pack():
    from .report import report

    assemble(ORDER)
    copy(R / "step_E/online_de03/verify.py", O / "verify.py")
    for part in ("protocol", "audit"):
        subset(KIT / part, O / part, {".json", ".csv", ".sha256", ".py"})
    copy(KIT / "reference/ABC_outcomes.csv", O / "reference/ABC_outcomes.csv")
    with (G / "portable_negative.log").open("w") as tests:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(R / "step_E/online_de03/check_negative.py"),
                str(O),
            ],
            check=True,
            stdout=tests,
            stderr=subprocess.STDOUT,
        )
    provenance()
    inventory()
    plot()
    report()
    zip_and_check()


if __name__ == "__main__":
    pack()
