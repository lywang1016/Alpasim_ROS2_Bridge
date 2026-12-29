"""Rebuild initial D command from archived B02 frame commits, with different suffixes."""

from pathlib import Path
import os
import json
from step_B.online_b02.session import Session
from step_B.cv_b01.planner import Planner
from step_B.cv_b01.cv import Frame, Box
from step_C.online_c02.clock import Clock, ProtocolError
from step_C.online_c02.world import Scope, RearAxle
from step_E.st_e02.geometry import map_for, read
from step_E.online_de03.r27 import R27
from .entry import select_d


def test():
    (root,) = Path(os.environ["BP"]).glob("runs/B-S2/*/live")
    source = Path(os.environ["T"]) / "validation/feed/D"
    cal = json.loads((root / "start.json").read_text())
    scope = Scope(**cal["scope"])
    c = cal["clock"]
    clock = Clock(c["first"], c["planned_last"], c["source_last"])
    mp = source / "S2.npz"
    z = read(mp)

    def fresh():
        return Session(
            Planner.from_map(
                scope,
                clock,
                edge=z["edge"],
                split=z["split"],
                lane=z["lane"],
                extent=z["extent"],
                vehicle_size=cal["size"],
                rig_to_box=cal["offset"],
            ),
            "B",
        )

    frames = []
    for i in range(-20, 3):
        d = read(root / f"frame_{i:03d}.npz")
        frames.append(
            Frame(
                scope,
                int(d["t_us"]),
                tuple(
                    Box(str(k), x, s, int(ch))
                    for k, x, s, ch in zip(
                        d["keys"], d["poses"], d["sizes"], d["channels"], strict=True
                    )
                ),
            )
        )
    for bad in ([frames[0], frames[0]], [frames[0], frames[2]]):
        env = fresh()
        try:
            for f in bad:
                env.observe(f)
        except ProtocolError:
            continue
        raise AssertionError("missed gap/duplicate")
    data = read(source / "B-S2-000.npz")
    hashes = []
    for stream in (
        frames,
        frames[:21],
        frames[:21] + [Frame(scope, x.t_us, ()) for x in frames[21:]],
    ):
        env = fresh()
        for frame in stream:
            if frame.t_us > clock.first:
                break
            env.observe(frame)
        sel = select_d(
            env,
            RearAxle(scope, clock.first, data["rig"]),
            data["xyz"],
            data["rot"],
            0,
            *data["state"],
            data["route"],
        )
        assert sel.winner == int(data["sent"])
        solver = R27("S2", 0, data["now"][:0], data["sizes"][:0])
        result, _ = sel.optimize(map_for(mp), solver)
        hashes.append((sel.winner, result.output["plan_hash"]))
    assert len(set(hashes)) == 1
    print("PASS duplicate, missing, complete / deleted / empty suffix", hashes)


if __name__ == "__main__":
    test()
