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
ARCHIVE = "DE04_Score_v2_Return.zip"
EXCLUDE = shutil.ignore_patterns(
    "*.pyc", "__pycache__", ".ruff_cache", ".pytest_cache", "*.so"
)
DELTA = (
    "step_B/online_de04",
    "step_C/score_v2",
    "step_D/online_de04",
    "step_E/score_de04",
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
    from run_record import write_run

    cp(Q / "RETURN.md", O / "README.md")
    write_run(O)
    for name in ("s5", "focus", "all", "integrated"):
        cp(T / name, O / "offline_outputs" / name)
    for p in (T / "history").iterdir():
        cp(
            p,
            O
            / (
                "research"
                if p.stem == "focus" or p.stem.startswith(("D-", "E-"))
                else "fixed"
            )
            / p.name,
        )
    for name in ("de03_fixed_pairs.csv", "de03_v2.csv"):
        cp(T / "all" / name, O / "fixed" / name)
    cp(T / "integrated/e02_fixed_pairs.csv", O / "fixed/e02_fixed_pairs.csv")
    cp(K, O / "reference/DE04_Score_v2")
    for name in ("verify.py", "independent.py"):
        cp(Q / name, O / name)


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
        raise ValueError("additional changes outside DE04")
    cp(T / "host", O / "code/host")
    for group in "DE":
        bundle = T / ("bundle" + group)
        expected = json.loads((G / f"container_{group}.json").read_text())["bundle"]
        for rel, h in expected.items():
            p = bundle / rel
            if sha(p) != h:
                raise ValueError(rel)
            if p.suffix != ".so":
                cp(p, O / "code/active" / group / rel)
                runtime.append(
                    diff(ORIG / "analysis" / bundle.name / rel, p, group + "/" + rel)
                )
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
    if (P / ARCHIVE).exists():
        raise FileExistsError(P / ARCHIVE)
    cp(target, P / ARCHIVE)
    if sha(P / ARCHIVE) != sha(target):
        raise ValueError("copy failed")
    (P / (ARCHIVE + ".sha256")).write_text(sha(target) + "  " + ARCHIVE + "\n")
    print(P / ARCHIVE, target.stat().st_size, sha(target), len(files) + 1)


if __name__ == "__main__":
    pack()
