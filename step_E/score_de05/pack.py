"""Package a verified copy, retaining all large native data locally."""

from pathlib import Path
import difflib
import os
import json
import re
import hashlib
import shutil
import subprocess
import sys
import zipfile

R, T, O, G, Q, K, P, N, ORIG, X = [
    Path(os.environ[n]) for n in ("R", "T", "O", "G", "Q", "K", "P", "N", "ORIG", "X")
]
PA = Path(os.environ["PA"])
ARCHIVE = "DE05_Road_Buffer_Return.zip"
EXCLUDE = shutil.ignore_patterns(
    "*.pyc", "__pycache__", ".ruff_cache", ".pytest_cache", "*.so"
)
DELTA = (
    "step_B/online_de05",
    "step_C/score_de05",
    "step_D/online_de05",
    "step_E/score_de05",
)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cp(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=EXCLUDE, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dst)


def offline():
    cp(K, O / "task")
    cp(T / "history", O / "fixed/DE03")
    for f in (
        "fixed",
        "actual",
        "reference",
        "historical",
        "legacy",
        "legacy_wire",
        "tests",
        "gates",
        "s5_review",
    ):
        cp(G / (f + ".log"), O / "tests" / (f + ".log"))
    for f in ("tests", "fixtures", "tools"):
        cp(PA / "DE04_Score_v2" / f, O / "code/DE04_offline" / f)
    for f in ("verify", "independent"):
        cp(Q / (f + ".py"), O / (f + ".py"))
    cp(T / "bundleD/dynamics.py", O / "dynamics.py")
    cp(Q / "RETURN.md", O / "README.md")
    command = [
        sys.executable,
        "-B",
        K / "verify_road.py",
        "--actual",
        O / "fixed/production.npz",
        "--closed",
        O,
    ]
    expected = json.loads((G / "history/scenes.json").read_text())
    labels = [f"{g}-{k}" for k in expected for g in "BCDE"]
    passed = [l for l in labels if (O / "closed_loop" / l / "export.json").exists()]
    if len(passed) != 12:
        command.extend(["--session", *passed])
    (O / "tests/attachment.log").write_text(subprocess.check_output(command, text=True))
    with (O / "README.md").open("a") as f:
        f.write("\n## 本次原机位置与命令\n\n```bash\n")
        import shlex

        for var in ("R", "N", "BASE", "U", "HF_HOME", "ZIP"):
            f.write(f"export {var}={shlex.quote(os.environ[var])}\n")
        f.write('cd "$R"\nentry=step_E/score_de05/run.sh\n"$entry" new\n')
        f.write("# 使用 new 返回的新批次路径，保留原批次\nexport P T\n")
        for op in ("s5", "review", "remaining", "score", "export", "report", "pack"):
            f.write(f'"$entry" {op}\n')
        f.write(
            "```\n\n本次原始会话保留于 `"
            + str(P / "runs")
            + "`。主机复核记录保留于 `"
            + str(P / "analysis")
            + "`。\n"
        )


def diff(old, new, name):
    first = old.read_text().splitlines(keepends=True) if old and old.is_file() else []
    return "".join(
        difflib.unified_diff(
            first,
            new.read_text().splitlines(keepends=True),
            fromfile="a/" + name if first else "/dev/null",
            tofile="b/" + name,
        )
    )


def sources():
    protected = set()
    docs = {f"step_{g}/README.md" for g in "BCDE"}
    for line in (G / "protected.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        if rel in docs:
            prior = T / "before" / rel
            if sha(prior) != h or not (R / rel).read_bytes().startswith(
                prior.read_bytes()
            ):
                raise ValueError(rel)
        elif sha(R / rel) != h:
            raise ValueError("prior source changed " + rel)
        protected.add(rel)
    patches = []
    runtime = []
    paths = set()
    for g in "ABCDE":
        base = "step_" + g
        cp(R / base, O / "code/bridge" / base)
        for p in (R / base).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = str(p.relative_to(R))
                paths.add(rel)
                if rel in docs or rel.startswith(DELTA):
                    patches.append(diff(T / "before" / rel, p, rel))
    if any(not name.startswith(DELTA) for name in paths - protected):
        raise ValueError("additional changes outside DE05")
    cp(T / "host", O / "code/host")
    host_manifest = json.loads((G / "host_sources.json").read_text())
    for rel, h in host_manifest.items():
        if sha(T / "host" / rel) != h:
            raise ValueError(rel)
    for name in ("host_sources.json", "container_D.json", "container_E.json"):
        cp(PA / "log" / name, O / "evidence/DE04" / name)
    deltas = []
    for name in ("host", "bundleD", "bundleE"):
        old, new = PA / name, T / name
        keys = sorted(
            {
                p.relative_to(root)
                for root in (old, new)
                for p in root.rglob("*")
                if p.is_file() and p.suffix not in (".so", ".pyc")
            }
        )
        for key in keys:
            a, b = old / key, new / key
            if a.is_file() and b.is_file() and sha(a) == sha(b):
                continue
            an, bn = map(
                lambda p: p.read_text().splitlines(keepends=True) if p.exists() else [],
                (a, b),
            )
            path = name + "/" + str(key)
            deltas.extend(
                difflib.unified_diff(
                    an,
                    bn,
                    fromfile="a/" + path if an else "/dev/null",
                    tofile="b/" + path if bn else "/dev/null",
                )
            )
    (O / "code/deployed.patch").write_text("".join(deltas))
    for group in "DE":
        bundle = T / ("bundle" + group)
        expected = json.loads((G / f"container_{group}.json").read_text())["bundle"]
        for rel, h in expected.items():
            p = bundle / rel
            if sha(p) != h:
                raise ValueError(rel)
            if p.suffix != ".so":
                cp(p, O / "code/active" / group / rel)
                runtime.append(diff(PA / bundle.name / rel, p, group + "/" + rel))
    (O / "code/bridge.patch").write_text("".join(patches))
    (O / "code/runtime.patch").write_text("".join(runtime))
    for name, path in [("bridge", R), ("native", N)]:
        for op, args in [
            ("revision", ["rev-parse", "HEAD"]),
            ("status", ["status", "--short"]),
        ]:
            value = subprocess.check_output(["git", "-C", path, *args], text=True)
            (G / (name + "." + op + ".after")).write_text(value)
    if (G / "native.status.after").read_bytes() != (G / "native.status").read_bytes():
        raise ValueError("native drift")
    (G / "immutable.json").write_text(
        json.dumps(
            dict(
                protected_files=len(protected - docs),
                append_only=sorted(docs),
                new=sorted(paths - protected),
                official_status_unchanged=True,
            ),
            indent=2,
        )
    )


def evidence():
    cp(G, O / "evidence")
    cp(P / "attempts", O / "evidence/attempts")
    cp(P / "log", O / "evidence/launch_logs")
    for f in X.glob("*.log"):
        cp(f, O / "evidence/scorer" / f.name)
    for folder in (P / "runs").glob("*/*"):
        if not folder.is_dir():
            continue
        root = O / "evidence/runs" / folder.parent.name / folder.name
        for name in [
            "setup/containers.json",
            "setup/wizard-args.json",
            "live/start.json",
            "live/complete.json",
            "setup/clip.csv",
            "request.json",
            "setup/verified.json",
            "native/generated-user-config-0.yaml",
            "native/controller-config.yaml",
            "native/driver-config.yaml",
            "native/eval-config.yaml",
            "native/trafficsim-config.yaml",
            "trace/evidence.json",
            "live/no_output.json",
            "finished.json",
            "sealed.json",
        ]:
            if (folder / name).is_file():
                cp(folder / name, root / name)
        for name in ["overlay", "recovery"]:
            if (folder / name).is_dir():
                cp(folder / name, root / name)
        if not (folder / "finished.json").exists():
            log = folder / "launch.log"
            if log.is_file():
                (root / "tail.txt").write_text(log.read_text(errors="replace")[-18000:])
            extra = P / "reviews" / folder.parent.name / folder.name
            if extra.exists():
                cp(extra, root / "technical")
    for f in O.rglob("*"):
        if f.is_file() and f.suffix in (
            ".log",
            ".json",
            ".py",
            ".csv",
            ".jsonl",
            ".yaml",
            ".txt",
            ".sh",
            ".md",
            ".patch",
        ):
            if re.search(
                rb"(?:hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{28,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----\s*[A-Za-z0-9+/]{20}|Bearer [A-Za-z0-9._-]{32,})",
                f.read_bytes(),
            ):
                raise ValueError("sensitive material: " + str(f))


def pack():
    offline()
    sources()
    evidence()
    for rel in (
        "REPORT.md",
        "SUMMARY.txt",
        "tables/versions.csv",
        "tables/paired.csv",
        "tables/road_consistency.csv",
        "tables/branches.csv",
        "tables/all_infeasible.csv",
        "tables/S4_summary.csv",
        "tables/S5_series.csv",
        "tables/S2_focus.csv",
        "figures/S5_all.png",
    ):
        if not (O / rel).is_file():
            raise FileNotFoundError(rel)
    manifest = O / "SHA256SUMS"
    if manifest.exists():
        manifest.rename(T / ("prior_manifest_" + sha(manifest)))
    test = subprocess.check_output(
        [sys.executable, "-B", O / "verify.py", O], text=True
    )
    print(test, flush=True)
    (O / "VERIFICATION.txt").write_text(test)
    files = sorted(
        p
        for p in O.rglob("*")
        if p.is_file() and p != O / "SHA256SUMS" and "__pycache__" not in p.parts
    )
    manifest = O / "SHA256SUMS"
    manifest.write_text("".join(f"{sha(p)}  {p.relative_to(O)}\n" for p in files))
    target = T / ARCHIVE
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for p in files + [manifest]:
            if p.is_symlink():
                raise ValueError(str(p))
            archive.write(p, p.relative_to(O))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files) + 1:
            raise ValueError("zip verification")
    import tempfile

    fresh = Path(tempfile.mkdtemp(prefix="unpacked_", dir=T))
    with zipfile.ZipFile(target) as archive:
        archive.extractall(fresh)
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=fresh, check=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with (T / "verified_from_zip.log").open("w") as log:
        print("PASS SHA256SUMS", len(files), fresh, file=log, flush=True)
        subprocess.run(
            [sys.executable, "-B", "verify.py"],
            cwd=fresh,
            env=env,
            stdout=log,
            check=True,
        )
        if "incomplete" not in test:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "task/verify_road.py",
                    "--actual",
                    "fixed/production.npz",
                    "--closed",
                    ".",
                ],
                cwd=fresh,
                env=env,
                stdout=log,
                check=True,
            )
    print(
        "verified",
        fresh,
        sha(target),
        len(files) + 1,
        target.stat().st_size,
        flush=True,
    )
    print((O / "SUMMARY.txt").read_text(), flush=True)
    print(target)


if __name__ == "__main__":
    pack()
