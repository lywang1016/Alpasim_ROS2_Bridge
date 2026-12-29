"""Group overlapping plan hits by target and preserve actual contact episodes separately."""

from collections import defaultdict
from itertools import groupby

from step_C.online_c02.local import O, require, rows, write


def spans(steps):
    groups = groupby(enumerate(steps), key=lambda k: k[1] - k[0])
    for _, g in groups:
        a = [x[1] for x in g]
        yield a[0], a[-1]


def run():
    tables = defaultdict(list)
    for z in rows(O / "targets.csv"):
        tables[(z["session"], z["actor"])].append(z)
    q = {(r["session"], int(r["step"])): r for r in rows(O / "risk_steps.csv")}
    contacts = defaultdict(list)
    for z in rows(O / "contacts.csv"):
        contacts[(z["session"], z["actor"])].append(z)
    out = []
    changes = []
    for (sid, actor), checks in tables.items():
        raw = {int(z["step"]): z for z in checks}
        require(len(raw) == len(checks), "duplicate target")
        first = checks[0]
        ident = {
            k: first[k] for k in ("label", "group", "run", "session", "actor", "focus")
        }
        history = [int(z["step"]) for z in checks if z["contact"] == "True"]
        require(
            sum(int(z["samples"]) for z in contacts[sid, actor]) == len(history),
            "target contacts",
        )
        contact = min(history, default=None)
        for name in (
            "cv_earliest",
            "b_cv_tick",
            "b_cv_raw_tick",
            "ref_earliest",
            "b_ref_tick",
            "b_ref_raw_tick",
            "edge_cv_tick",
            "edge_ref_tick",
            "b_native_hit",
            "edge_native_hit",
        ):
            # Terminal is diagnostic only. Same decision basis as risk_summary.
            indexes = [
                i
                for i, z in raw.items()
                if z["terminal"] == "False" and int(z[name]) > 0
            ]
            start = indexes[0] if indexes else None
            hits = list(spans(indexes))
            point = None if start is None else raw[start]
            lead = None if point is None or name.endswith("hit") else int(point[name])
            during = [i for i in indexes if contact is None or i < contact]
            end = (
                min(
                    (contact if contact is not None else 10**9),
                    max(i for ss, i in q if ss == sid),
                )
                - 1
            )
            approach = 0
            valid = set(during)
            while end - approach in valid:
                approach += 1
            out.append(
                ident
                | dict(
                    view=name,
                    windows=len(indexes),
                    segments=len(hits),
                    ranges="|".join(f"{a}-{b}" for a, b in hits) or "-",
                    first_step=start,
                    first_us=point["t0_us"] if point else None,
                    tick_at_first=lead,
                    target_us_at_first=int(point["t0_us"]) + lead * 100000
                    if lead
                    else None,
                    first_changed=int(point["edge"] != point["winner"])
                    if point
                    else None,
                    first_issued=q[sid, start]["issued"] if point else None,
                    cv_hits_at_first=point["cv_hits"] if point else None,
                    ref_hits_at_first=point["ref_hits"] if point else None,
                    switched_windows=sum(int(q[sid, i]["issued"]) for i in indexes),
                    precontact_or_end=len(during),
                    consecutive_to_contact_or_end=approach,
                    actual_contact_episodes=len(contacts[sid, actor]),
                    actual_contact_samples=len(history),
                    first_contact_step=contact,
                    lead_to_contact_s=(contact - during[0]) / 10
                    if during and contact is not None
                    else None,
                )
            )
        for i, r in raw.items():
            if r["terminal"] == "True":
                continue
            miss = not int(r["b_cv_tick"]) and int(r["b_ref_tick"]) > 0
            added = not int(r["edge_ref_raw_tick"]) and int(r["b_ref_raw_tick"]) > 0
            if miss or added:
                changes.append(
                    ident
                    | dict(
                        step=i,
                        t0_us=r["t0_us"],
                        edge=r["edge"],
                        winner=r["winner"],
                        sent=r["sent"],
                        actor_miss=int(miss),
                        actor_added_raw=int(added),
                        b_cv_tick=r["b_cv_tick"],
                        b_ref_tick=r["b_ref_tick"],
                        b_ref_raw_tick=r["b_ref_raw_tick"],
                        any_target_full_miss=q[sid, i]["misses"],
                        any_target_added_raw=q[sid, i]["raw_new"],
                        cv_hits=r["cv_hits"],
                        ref_hits=r["ref_hits"],
                        b_native_hit=r["b_native_hit"],
                        actual_first_contact_step=contact,
                    )
                )
    write(O / "target_summary.csv", out)
    write(O / "target_changes.csv", changes)
    print(
        "Actors",
        len(tables),
        "Views",
        len(out),
        "actor-specific misses or new overlaps",
        len(changes),
    )


if __name__ == "__main__":
    run()
