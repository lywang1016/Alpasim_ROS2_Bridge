"""Bind scope and strip non-planning channels before starting any R2 search."""

import hashlib
import os
from pathlib import Path

import numpy as np

from ..path_cost import Rejected
from ..stomp_e01.parent import fit
from ..stomp_e01.replay import CACHE, LOCK, check, rows, table, verify


def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def rebuild(xyz, rot):
    poses = np.c_[xyz[:, :2], np.arctan2(rot[:, 1, 0], rot[:, 0, 0])]
    try:
        return fit(poses, curve=True), ""
    except Rejected as e:
        if str(e) != "irregular parent tangent":
            raise
        return fit(poses, curve=True, coalesce=True), str(e)


def bind(root, base, kit):
    dest = root / "snapshots"
    dest.mkdir()
    raw = rows(root / "input/inputs.csv")
    scope = rows(kit / "scope.csv")
    check(len(raw) == len(scope) == 1120 and sum(int(r["smoke"]) for r in scope) == 46, "scope")
    roster = []
    for r, t in zip(raw, scope, strict=True):
        for k in ("label", "session", "step", "t0_us", "sha256", "obs_sha", "sent"):
            check(t[k] == r["k" if k == "sent" else k], "scope " + k)
        f = Path(r["choice"])
        obs = Path(r["observation"])
        verify(f, r["sha256"])
        verify(obs, r["obs_sha"])
        name = r["label"] + "-%03d" % int(r["step"])
        mp = base / CACHE / "cache" / (r["label"][2:] + ".npz")
        with np.load(mp) as m:
            dims, offset = m["dims"], m["offset"]
        check(int(r["static_boxes"]) == 0, "unexpected static input in this fixed batch")
        if r["label"][0] == "B":
            with np.load(obs) as b:
                check(
                    int(b["t_us"]) == int(t["t0_us"]) and not (b["channels"] == 3).any(),
                    "B observation",
                )
        with np.load(f) as z:
            k = int(r["k"])
            xyz, rot, rig = (
                z["sdk_xyz"][k].astype(float),
                z["sdk_rot"][k].astype(float),
                z["rig"].astype(float),
            )
            check(
                xyz.shape == (64, 3)
                and np.isfinite(xyz).all()
                and not (z["om"][k].any() or z["rm"][k].any()),
                "SDK",
            )
            # Precheck has compared all C frames against the same-clock ASL.
            (parent, _, _, _), fix = rebuild(xyz, rot)
            file = dest / (name + ".npz")
            np.savez(
                file,
                xyz=xyz,
                rot=rot,
                rig=rig,
                dims=dims,
                offset=offset,
                actors=np.empty((0, 7)),
                sizes=np.empty((0, 3)),
                road=z["road"][k],
                box=z["box_r"][k],
            )
        roster.append(
            dict(
                **t,
                name=name,
                source=sha(file),
                fit_fix=fix,
                max_xy=parent.xy_error,
                max_yaw=parent.yaw_error,
                arc=parent.u[-1],
                merged=parent.merged,
            )
        )
        if fix:
            print(name, roster[-1])
    for k in {x["label"][2:] for x in roster}:
        verify(base / CACHE / "cache" / (k + ".npz"), LOCK["maps"][k])
    table(root / "roster.csv", roster)
    print("PASS", len(roster), "snapshots")


if __name__ == "__main__":
    bind(*(Path(os.environ[k]) for k in ("Z", "BASE", "K")))
