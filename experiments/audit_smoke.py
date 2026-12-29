"""Offline readback of explicitly named development recordings. Never dispatches work."""

import argparse
import re
from pathlib import Path

from release import generation, plan, require, clean, pin
from environment import config
from tools.check_storage import inspect
from school import exclusive, LOCAL
from a_pilot.common import readj
from ledger import history
from deliver import finish


def readback(group, commits, out, settings):
    s = settings["storage"]
    mid = inspect(s, read_only=True)["mount_id"]

    def guard():
        inspect(s, expected_id=mid, read_only=True)

    rows = None
    roots = []
    for sha in commits:
        require(re.fullmatch("[0-9a-f]{40}", sha) is not None, "full SHA only")
        root = s["archive"] / "SMOKE" / sha / group
        require(root.resolve(strict=True) == root, "no remapped SMOKE path")
        identity = readj(root / "identity.json")
        dispatch = readj(root / "dispatch.json")
        if rows is None:
            rows = plan(group, "SMOKE", version=generation(dispatch[0]))
        require(
            identity["commit"] == sha
            and identity["mode"] == "SMOKE"
            and identity["group"] == group
            and dispatch == rows
            and identity["plan"] == pin(rows),
            "development provenance",
        )
        roots.append((root, identity))
    require(len({i["software"] for _, i in roots}) == 1, "software drift")
    records = []
    for row in rows:
        found = []
        for root, identity in roots:
            guard()
            folder = root / "scenes" / row["key"]
            if not folder.exists():
                continue
            require(readj(folder / "scene.json") == row, "claim")
            found.extend(history(folder, row, pin(identity), read_only=True))
        require(
            found
            and all(
                end["state"] == "TECHNICAL" and not (p / "raw/started.json").exists()
                for p, end in found[:-1]
            ),
            "duplicate drive or incomplete smoke",
        )
        records.append(found)
    root = roots[-1][0]
    h = readj(sorted((root / "checks").glob("*.json"))[-1])
    require(
        not out.is_relative_to(s["archive"]) and not out.is_relative_to(s["usdz"]),
        "use an isolated output location",
    )
    out.mkdir(exist_ok=True, parents=True)
    with exclusive(out / ".readback.lock"):
        return finish(root, rows, records, h, guard, audit_dir=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=list("ABCDE"))
    parser.add_argument("captures", nargs="+")
    parser.add_argument("--config", type=Path, default=LOCAL)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    print("Analysis commit", clean(), flush=True)
    raise SystemExit(
        readback(a.group, a.captures, a.output.resolve(), config(a.config))
    )
