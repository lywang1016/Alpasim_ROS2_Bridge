"""Seal small artifacts, check an independent extraction and publish without overwriting."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from step_C.online_c02.verify_return import need, verify


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(root, output):
    with (root / "tests/table_readback.log").open("w") as report, redirect_stdout(report):
        verify(root, False)
    safe = {
        ".py",
        ".sh",
        ".md",
        ".diff",
        ".log",
        ".txt",
        ".cpp",
        ".csv",
        ".json",
        ".png",
        ".time",
        ".pre",
        ".before",
        ".after",
    }
    files = []
    for p in sorted(root.rglob("*")):
        need(not p.is_symlink(), p)
        if not p.is_file() or p == root / "SHA256SUMS":
            continue
        need(p.suffix in safe and p.stat().st_size < 12 * 2**20, p)
        if p.suffix == ".png":
            need(p.parent == root / "figures", p)
        else:
            raw = p.read_text()
            for needle in (
                "-----BEGIN PRIVATE KEY-----",
                "Authorization: Bearer ",
                "hf_" + "token=",
                "https://huggingface.co/api/",
            ):
                need(needle not in raw or p.name == "ship.py", p)
        files.append(p)
    listing = root / "SHA256SUMS"
    listing.write_text("".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in files))
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for p in [*files, listing]:
            z.write(p, str(p.relative_to(root)))


def independent(archive, folder):
    folder.mkdir()
    with zipfile.ZipFile(archive) as z:
        need(z.testzip() is None, "CRC error")
        need(len(set(z.namelist())) == len(z.namelist()), "duplicate entry")
        for name in z.namelist():
            need((folder / name).resolve().is_relative_to(folder.resolve()), "outside zip")
        z.extractall(folder)
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], check=True, cwd=folder)
    return subprocess.check_output(
        [sys.executable, "-I", "-B", "code/step_C/online_c02/verify_return.py", "."],
        text=True,
        cwd=folder,
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("publish_dir", type=Path)
    args = parser.parse_args()
    out = args.publish_dir
    final = out / "C02_Online_BEV_Return.zip"
    need(not final.exists() and not (out / "return").exists(), "already published")
    with tempfile.TemporaryDirectory(prefix="verification-", dir=out) as td:
        work = Path(td)
        tmp = work / "candidate.zip"
        build(args.root, tmp)
        checks = independent(tmp, work / "return")
        stamp = sha(tmp)
        (work / "return").rename(out / "return")
        tmp.rename(final)
    need(sha(final) == stamp, "transfer")
    (out / "return_check.log").write_text(checks + stamp + "  " + final.name + "\n")
    print(checks, final, final.stat().st_size, stamp)


if __name__ == "__main__":
    run()
