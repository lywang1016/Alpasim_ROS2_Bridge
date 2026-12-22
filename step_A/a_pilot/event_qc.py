"""Post-handover diagnostics. Units are simulation microseconds, seconds and rig km."""

import itertools
from math import isfinite

from .common import require

STEP = 100_000
PAIR_COLUMNS = ["t_s", "actor_alias", "pair_fault"]


def flag(value):
    require(value in (0, 1), "Nonbinary or unknown flag")
    return bool(value)


def blocks(times, active, risk, visible=None):
    """Count observed runs, tagging uncertain boundaries without inventing separation."""
    n = len(times)
    require(
        len(active) == len(risk) == n and all(not f or a for a, f in zip(active, risk)),
        "Inconsistent risk or active mask",
    )
    out = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        first = i
        while i + 1 < n and active[i + 1] and times[i + 1] - times[i] == STEP:
            i += 1
        left = (
            "window"
            if first == 0
            else "gap"
            if times[first] - times[first - 1] != STEP
            else "actor_absent"
            if visible is not None and not visible[first - 1]
            else None
        )
        right = (
            "window"
            if i + 1 == n
            else "gap"
            if times[i + 1] - times[i] != STEP
            else "actor_absent"
            if visible is not None and not visible[i + 1]
            else None
        )
        out.append(
            {
                "first_s": times[first] / 1e6,
                "last_observed_s": times[i] / 1e6,
                "sampled_points": i - first + 1,
                "risk_at_onset": bool(risk[first]),
                "risk_ever": any(risk[first : i + 1]),
                "start_at_window": first == 0,
                "end_at_window": i == n - 1,
                "confirmed_onset_risk": None if left else bool(risk[first]),
                "left_censored": left is not None,
                "right_censored": right is not None,
                "left_reason": left,
                "right_reason": right,
            }
        )
        i += 1
    return {
        "total": len(out),
        "at_onset": sum(r["risk_at_onset"] for r in out),
        "ever": sum(r["risk_ever"] for r in out),
        "episodes": out,
    }


def ttc_stages(times, contacts, proximity, threshold, cap):
    """Count observed samples separately from intervals, including a possible terminal hit."""
    require(0 < threshold <= cap and len(proximity) == len(times) == len(contacts), "TTC schema")
    valid, censored, below, tau = [], [], [], []
    for t, r in zip(times, proximity):
        require(round(r["t_s"] * 1e6) == t, "TTC clock mismatch")
        ok, bound, value = flag(r["ttc_valid"]), flag(r["ttc_censored"]), r["ttc_xy_s"]
        require(not bound or ok, "Unknown TTC cannot be right-censored")
        if ok and not bound:
            require(
                value is not None and isfinite(value) and 0 <= value <= cap + 1e-7,
                "Invalid measured TTC",
            )
        else:
            require(value is None, "Finite TTC conflicts with mask")
        valid.append(ok)
        censored.append(bound)
        tau.append(value)
        below.append(value is not None and value < threshold)
    first = next((i for i, b in enumerate(contacts) if b), len(times))

    def stage(mask):
        selected = [i for i, v in enumerate(mask) if v]
        intervals = [i for i in selected if i + 1 < len(times) and times[i + 1] - times[i] == STEP]
        n = sum(valid[i] for i in intervals)
        low = sum(below[i] for i in intervals)
        n_cens = sum(censored[i] for i in intervals)
        hits = [i for i in selected if below[i]]
        return {
            "samples": len(selected),
            "intervals": len(intervals),
            "elapsed_s": len(intervals) / 10,
            "valid_s": n / 10,
            "unknown_s": (len(intervals) - n) / 10,
            "measured_s": (n - n_cens) / 10,
            "censored_s": n_cens / 10,
            "censored_samples": sum(censored[i] for i in selected),
            "missing_samples": sum(not valid[i] for i in selected),
            "below_s": low / 10 if n else None,
            "below_share": low / n if n else None,
            "below_samples": len(hits),
            "below_any": bool(hits) if any(valid[i] for i in selected) else None,
            "first_below_s": times[hits[0]] / 1e6 if hits else None,
            "min_measured_s": min((tau[i] for i in intervals if tau[i] is not None), default=None),
            "min_sample_s": min((tau[i] for i in selected if tau[i] is not None), default=None),
        }

    results = {
        "full": stage([True] * len(times)),
        "before_first_contact": stage([i < first for i in range(len(times))]),
        "outside_contact": stage([not v for v in contacts]),
        "during_contact": stage(contacts),
    }
    for k in (
        "samples",
        "intervals",
        "valid_s",
        "unknown_s",
        "censored_s",
        "below_s",
        "below_samples",
    ):
        require(
            abs(
                (results["full"][k] or 0)
                - sum(results[s][k] or 0 for s in ("outside_contact", "during_contact"))
            )
            < 1e-8,
            "TTC phase union mismatch",
        )
    return results


def contact_pairs(times, snapshots, yes, fault):
    require(len(times) == len(snapshots), "Missing actor observations")
    by_actor = {}
    pairs = []
    directions = {"front": 0, "lateral": 0, "rear": 0}
    for i, (present, hits) in enumerate(snapshots):
        require(set(hits) <= present and set(hits.values()) <= directions.keys(), "Unknown contact")
        require(bool(hits) == yes[i], "Actor union mismatch")
        require(any(d != "rear" for d in hits.values()) == fault[i], "Actor fault union mismatch")
        for actor, d in sorted(hits.items()):
            record = by_actor.setdefault(actor, {})
            record[i] = d != "rear"
            pairs.append((i, actor, d != "rear"))
            directions[d] += 1
    aliases = {actor: f"p{i:03d}" for i, actor in enumerate(by_actor, 1)}
    rows = [
        {"t_s": times[i] / 1e6, "actor_alias": aliases[k], "pair_fault": int(v)}
        for i, k, v in pairs
    ]
    details = []
    for actor, hits in by_actor.items():
        present = [actor in group for group, _ in snapshots]
        events = blocks(
            times,
            [i in hits for i in range(len(times))],
            [hits.get(i, False) for i in range(len(times))],
            present,
        )
        details.extend(events["episodes"])
    counts = {
        "total": len(details),
        "at_onset": sum(d["risk_at_onset"] for d in details),
        "ever": sum(d["risk_ever"] for d in details),
    }
    return rows, counts, details, directions


def analyze(rows, snapshots, proximity, km, threshold, cap, *, complete):
    """All exposure rates use eligible, contiguous post-handover distance, once per rollout."""
    require(len(rows) > 1 and isfinite(km) and km >= 0, "Missing timeline or invalid distance")
    times = [r["ts"] - rows[0]["ts"] for r in rows]
    require(all(round(r["t_s"] * 1e6) == t for r, t in zip(rows, times)), "Time origin mismatch")
    require(all(a < b for a, b in itertools.pairwise(times)), "Out-of-order time")
    gaps = sum(b - a != STEP for a, b in itertools.pairwise(times))
    yes, fault, off = [], [], []
    for r in rows:
        front, side, rear = [flag(r["collision_" + k]) for k in ("front", "lateral", "rear")]
        yes.append(flag(r["collision_any"]))
        fault.append(front or side)
        off.append(flag(r["offroad"]))
        require(
            yes[-1] == (front or side or rear) and fault[-1] == flag(r["fault"]),
            "Direction conflict",
        )
    active = [c or o for c, o in zip(yes, off)]
    hard = [f or o for f, o in zip(fault, off)]
    combined = blocks(times, active, hard)
    collision = blocks(times, yes, fault)
    pairs, counts, details, directions = contact_pairs(times, snapshots, yes, fault)
    eligible = bool(complete and gaps == 0)
    denominator = km if eligible else None
    exposure = {
        "km": denominator,
        "eligible": eligible,
        "unit": "post-handover XY rig km",
        "any_or_off_count": combined["total"],
        "fault_or_off_count": combined["ever"],
        "fault_or_off_at_onset_count": combined["at_onset"],
    }
    for key, n in [
        ("any_or_off", combined["total"]),
        ("fault_or_off", combined["ever"]),
        ("fault_or_off_at_onset", combined["at_onset"]),
        ("pair", counts["total"]),
        ("pair_fault_at_onset", counts["at_onset"]),
        ("pair_fault_ever", counts["ever"]),
    ]:
        exposure[key + "_per_1000km"] = n * 1000 / denominator if denominator else None
        exposure[key + "_km_per_episode"] = denominator / n if denominator and n else None
    require(0 <= combined["at_onset"] <= combined["ever"] <= combined["total"], "Event subset")
    exposure.update(
        pair_count=counts["total"],
        pair_fault_at_onset_count=counts["at_onset"],
        pair_fault_ever_count=counts["ever"],
        fault_or_off_basis="ever within union block",
        onset_basis="first observed sample; true onset unknown if left censored",
    )
    result = {
        "collision_time_blocks": collision,
        "collision_or_offroad_time_blocks": combined,
        "legacy_fault_flag_blocks": blocks(times, fault, fault)["total"],
        "legacy_fault_or_offroad_flag_blocks": blocks(times, hard, hard)["total"],
        "rollout": {
            "collision": any(yes),
            "fault": any(fault),
            "offroad": any(off),
            "any_or_off": any(active),
            "fault_or_off": any(hard),
        },
        "pair_episodes": counts,
        "pair_details": details,
        "unique_touching_actors": len({r["actor_alias"] for r in pairs}),
        "pair_samples": len(pairs),
        "pair_directions": directions,
        "pair_union_mismatches": 0,
        "pair_fault_union_mismatches": 0,
        "clock_gaps": gaps,
        "complete_rollout": eligible,
        "exposure": exposure,
        "ttc": ttc_stages(times, yes, proximity, threshold, cap),
        "threshold_s": threshold,
        "cap_s": cap,
    }
    return result, pairs
