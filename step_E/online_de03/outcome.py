"""Post-seal common-window official scoring and separate contact diagnostics."""

import sys
from step_C.online_c02.local import P, rows, write, read, save, require
from step_C.online_c02.datasets import X, driving
from step_C.online_c02.evaluate import evaluate
from step_C.online_c02.contacts import measure


def score(label):
    src = P / "reviews" / label
    gate = read(src / "gate.json")
    require(gate["status"] == "PASS", "unverified run")
    evaluate(label)
    home = X / "tables" / label
    home.mkdir(parents=True, exist_ok=True)
    ev = X / "eval" / label
    result = read(ev / "result.json")
    q, ctrl = rows(src / "choices.csv"), rows(src / "controls.csv")[:-1]
    require(
        len(q) == gate["nodes"]
        and len(ctrl) == gate["intervals"]
        and result["session"] == gate["session"]
        and result["evaluation_end_us"] == gate["clock"]["last"],
        "endpoint",
    )
    result.update(driving(ctrl, q))
    result.update(
        proposed_switch=gate["proposals"],
        issued_switch=gate["issued"],
        progress_na_controls=sum(z["progress_ok"] == "False" for z in q[:-1]),
        progress_na_nodes=gate["progress_missing"],
        all_risky=sum(int(z["all_risky"]) for z in q[:-1]),
        max_rig_A_m=gate["max_rig_A_m"],
        first_switch=gate["first_switch"],
    )
    events = rows(ev / "times.csv")
    by_ts = {int(r["t0_us"]): r for r in q}
    for e in events:
        t = int(e["ts"])
        e.update(
            label=label,
            session=gate["session"],
            step=by_ts[t]["step"],
            in_score=int(t <= result["score_end_us"]),
        )
    write(home / "events.csv", events)
    measure(label)
    from .delivery import inspect

    inspect(label)
    write(home / "outcome.csv", [result])
    save(
        home / "done.json",
        dict(seal=gate["seal"], session=gate["session"], U=result["U_common"]),
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        score(label)
