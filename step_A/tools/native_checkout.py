#!/usr/bin/env python3
"""Check a native checkout or explicitly provision a new sibling at a pinned commit."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_inputs import BASE, check_native, check_nav, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=BASE.parent.parent / "alpasim_official_edge")
    p.add_argument(
        "--clone", action="store_true", help="Allow network access for a missing directory only"
    )
    p.add_argument(
        "--with-lfs",
        action="store_true",
        help="On a NEW clone, fetch navigation and hood LFS objects. On existing clones, only verify navigation.",
    )
    args = p.parse_args()
    lock = json.loads((BASE / "config/reference.lock.json").read_text(encoding="utf-8"))
    dest = args.path.expanduser().absolute()
    if os.path.lexists(dest):
        print("Checking existing directory. No fetch, checkout, reset or pull.")
        check_native(dest, lock)
        if args.with_lfs:
            check_nav(dest, lock)
        return
    require(args.clone, "Native checkout missing. Add --clone to provision a new sibling.")
    dest = dest.parent.resolve(strict=True) / dest.name
    repo = BASE.parent.resolve()
    require(
        repo != dest and repo not in dest.parents, "Keep native checkout outside the Bridge repository"
    )
    require(lock["native_origin"] == "https://github.com/NVlabs/alpasim.git", "Unexpected native origin")
    # Only edit our temporary directory, never an existing checkout.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".native-stage-") as scratch:
        stage = Path(scratch) / "src"
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        subprocess.run(
            ["git", "clone", "--no-checkout", lock["native_origin"], str(stage)], env=env, check=True
        )
        cmd = ["git", "-C", str(stage)]
        subprocess.run(cmd + ["checkout", "--detach", lock["native_commit"]], env=env, check=True)
        if args.with_lfs:
            subprocess.run(
                cmd
                + [
                    "lfs",
                    "pull",
                    "--include=data/nav/v5_anonymized/**,"
                    "data/scenes/ego_textures/**,data/ego-hood-transforms/**,data/nre-artifacts/ego-hoods/**",
                    "--exclude=",
                ],
                check=True,
            )
            check_nav(stage, lock)
        check_native(stage, lock)
        require(not os.path.lexists(dest), "Destination appeared during clone. Check it separately.")
        stage.rename(dest)
    print(f"Created {dest}. Check hood textures, SDK, containers and model separately.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"FAILED  {exc}")
