"""DE06 candidate identity, stable ranking and export invariants."""

import math
import re


def rank(c):
    return c["F"], c["S2"], c["Q"], c["kind"] == "P"


def winner(pool):
    if not pool or pool[0]["kind"] != "P":
        raise ValueError("missing original parent")
    seen = set()
    for i, c in enumerate(pool):
        if (
            c["kind"] not in ("P", "OPT", "BRAKE")
            or (c["kind"] == "P") != (i == 0)
            or type(c["F"]) is not int
            or c["F"] not in (0, 1)
            or not isinstance(c["id"], str)
            or not c["id"]
            or c["id"] in seen
            or not isinstance(c["hash"], str)
            or not re.fullmatch("[a-f0-9]{64}", c["hash"])
            or not all(
                type(c[k]) in (float, int) and math.isfinite(c[k]) for k in ("S2", "Q")
            )
        ):
            raise ValueError("invalid DE06 candidate")
        seen.add(c["id"])
    return max(pool, key=rank)


def verify(record):
    pool = record["pool"]
    best = winner(pool)
    brake = [v for v in pool if v["kind"] == "BRAKE"]
    needed = not any(v["F"] for v in pool if v["kind"] != "BRAKE")
    if (
        record["brake_attempted"] is not needed
        or (brake and (not needed or pool[-len(brake) :] != brake))
        or bool(record["brake_error"]) != (needed and not brake)
        or record["all_F0"] is not (best["F"] == 0)
        or record["parent_hash"] != pool[0]["hash"]
        or record["chosen_id"] != best["id"]
        or record["out_hash"] != best["hash"]
    ):
        raise ValueError("inconsistent final selection")
    return best


def explain(pool, best):
    if best["kind"] == "BRAKE":
        return "brake_repair" if best["F"] else "brake_best_F0"
    if best["kind"] == "OPT":
        return (
            "optimized_repair" if best["F"] and not pool[0]["F"] else "optimized_better"
        )
    if len(pool) == 1:
        return "parent_only"
    other = max(pool[1:], key=rank)
    if best["F"] > other["F"]:
        return "parent_feasible_only"
    return "parent_tie" if rank(best)[:3] == rank(other)[:3] else "parent_better"
