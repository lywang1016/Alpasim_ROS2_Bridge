"""Hash, package, extract in a fresh directory, and execute the archived standard-library verifier."""

import csv
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from .verify_return import need, table, verify


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(root):
    lines = []
    for p in sorted(root.rglob("*")):
        need(not p.is_symlink(), str(p))
        if p.is_dir() or p == root / "SHA256SUMS":
            continue
        rel = p.relative_to(root)
        need(
            p.suffix.lower()
            in {
                "",
                ".log",
                ".txt",
                ".md",
                ".py",
                ".sh",
                ".csv",
                ".cpp",
                ".patch",
                ".sha256",
                ".time",
                ".json",
                ".yaml",
                ".before",
                ".after",
                ".png",
            },
            str(rel),
        )
        if p.suffix == ".png":
            need(rel.parts[0] == "figures" and p.stat().st_size < 2000000, str(rel))
        else:
            text = p.read_text()
            need(
                not re.search(
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:hf_|ghp_)[A-Za-z0-9]{28,}|(?:Bearer|Basic) [A-Za-z0-9+/=]{26,}",
                    text,
                ),
                str(rel),
            )
        lines.append(digest(p) + "  " + str(rel) + "\n")
    (root / "SHA256SUMS").write_text("".join(lines))


def negatives(root):
    # Only mutate throw-away copies. Run semantic checks without the outer manifest.
    with tempfile.TemporaryDirectory() as td:
        trial = Path(td) / "trial"
        shutil.copytree(root, trial)
        for file, field, value in [
            ("observations", "observed_through_us", "0"),
            ("controls", "mpc_vs_sdk_m", "1.0"),
            ("controls", "next_x", "-123.0"),
            ("choices", "sent", "NA"),
            ("scores", "S", "-1.0"),
            ("recorded", "recorded_Q", "-1.0"),
            ("risk_summary", "b_halo", "-1"),
            ("outcomes", "U_common", "-1.0"),
        ]:
            p = trial / (file + ".csv")
            a = table(p)
            next(x for x in a if x["group"] == "B")[field] = value
            with p.open("w", newline="") as f:
                writer = csv.DictWriter(f, list(a[0]))
                writer.writeheader()
                writer.writerows(a)
            try:
                verify(trial, with_sha=False)
            except ValueError as err:
                print("Rejected in temporary copy", file, field, str(err)[:68])
            else:
                raise AssertionError((file, field, "corrupt value accepted"))
            shutil.copyfile(root / p.name, p)


def run(root, archive):
    need(
        not archive.exists() and not archive.resolve().is_relative_to(root.resolve()),
        "fresh destination",
    )
    report = io.StringIO()
    with redirect_stdout(report):
        verify(root, with_sha=False)
        negatives(root)
    (root / "tests" / "semantic.log").write_text(report.getvalue())
    print(report.getvalue())
    manifest(root)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, str(p.relative_to(root)))
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(archive) as z:
            need(
                z.testzip() is None and len(z.namelist()) == len(set(z.namelist())),
                "zip integrity",
            )
            z.extractall(td)
        verifier = Path(td) / "code/step_B/online_b02/verify_return.py"
        subprocess.run(
            [sys.executable, "-I", "-B", str(verifier), td], cwd=td, check=True
        )
    result = digest(archive) + "  " + archive.name + "\n"
    archive.with_suffix(".zip.sha256").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
