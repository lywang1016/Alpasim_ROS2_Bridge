"""Read-only DE05 regression against an explicitly supplied development snapshot."""

import argparse
import csv
import json
from pathlib import Path

from assessment import evidence, values
from readback import check_source, delivered
from a_pilot.common import digest, one, readj, require
from a_pilot.native import layout
from step_D.online_de05.protocol import ORDER


def recheck(batch, index, dest):
    with index.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    require(tuple(r["label"] for r in rows) == ORDER, "unexpected legacy inputs")
    dest.mkdir(parents=True)
    proof = []
    for r in rows:
        name = r["label"]
        job = one((batch / "runs" / name).glob("run-*"), name)
        req = readj(job / "request.json")
        clock = req["clock"]
        group = name[0]
        mods = check_source(job, group)
        steps, stats = delivered(job, group, clock)
        out = dest / name
        m = evidence(job, out, clock, Path(req["asset"]["path"]))
        c = values(m)
        fields = dict(
            nodes=len(steps),
            intervals=len(steps) - 1,
            U_common=c["X"],
            collision_any_episodes=c["AX"],
            offroad_episodes=m["score"]["after_handover"]["offroad"]["episodes"],
            first_decision_us=steps[0]["t0_us"],
            evaluation_end_us=steps[-1]["t0_us"],
            score_end_us=steps[m["official"]["score_frames"] - 1]["t0_us"],
        )
        for k, v in fields.items():
            require(abs(float(r[k]) - v) < 1e-9, (name, k, r[k], v))
        holds = [
            dict(
                step=i,
                **{
                    k: x[k]
                    for k in (
                        "t0_us",
                        "reference_hash",
                        "exact_mpc",
                        "status",
                        "command",
                        "prior_command",
                        "held",
                    )
                },
            )
            for i, x in enumerate(steps[:-1])
            if x["failed"]
        ]
        if name == "D-S5":
            require(
                len(holds) == 1 and holds[0]["step"] == 19 and holds[0]["held"], "D-S5"
            )
        if name in ("B-S4", "C-S4"):
            require(
                c["X"] == 1
                and c["AL"]
                and not c["Y"]
                and bool(c["AM"]) == (name == "B-S4")
                and fields["score_end_us"] < fields["evaluation_end_us"],
                "S4 full window",
            )
        item = dict(
            label=name,
            **fields,
            failures=holds,
            exact_mpc=sum(s["exact_mpc"] for s in steps[:-1]),
            modules=len(mods["modules"]),
            contact_frames=m["score"]["after_handover"]["collision_any"][
                "sampled_points"
            ],
            score_recomputed=m["official"]["recomputed_U"],
            score_max_error=m["official"]["max_error"],
            GT_denominator=m["denominator"],
            any_collision=bool(c["AL"]),
            any_fault=bool(c["AM"]),
            any_offroad=bool(c["AN"]),
            stomp=sum(s.get("stomp_calls", 0) for s in steps),
            st=sum(s.get("st_calls", 0) for s in steps),
            plans_checked=sum(s.get("plans_checked", 0) for s in steps),
            full_status="PASS",
            ASL=digest(layout(job / "native")["asl"]),
        )
        proof.append(item)
        print("PASS historical", name, item["U_common"], item["exact_mpc"], flush=True)
    (dest / "DE05_readback.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("index", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    recheck(args.archive, args.index, args.output)
