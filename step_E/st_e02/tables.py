"""Join the sealed decision and blinded review by artifact, never reselect."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .export import EXTRA, HEADER, KIT, MAIN, ROOT, V, check, rows, write


def collect():
    batch = Path(os.environ["BP"]) / "return"
    history = {
        r["label"]: min(
            [int(r[k]) for k in ("collision_any_us", "offroad_us") if r[k] != "NA"]
            or [10**20]
        )
        for r in rows(batch / "outcomes.csv")
    }
    six = defaultdict(list)
    for r in rows(batch / "scores.csv"):
        if r["group"] in ("B", "C"):
            six[(r["session"], r["step"])].append(r)
    ref = {r["name"]: r for b in "ED" for r in rows(V / (b + "_bindings.csv"))}
    r2 = {
        r["artifact"]: r
        for s in ("main", "extra")
        for r in rows(Path(os.environ["Z"]) / s / "runs.csv")
    }
    clock = {r["name"]: r for r in rows(V / "clock.csv")}
    gate = []
    motion = []
    native = []
    result = []
    fails = []
    runtime = []
    hist = []
    reject = []
    search = []
    trace = []
    review = []
    special = []
    for f in ("scope", "scope_s5_extra"):
        for job in rows(KIT / (f + ".csv")):
            main = f == "scope"
            b = job["branch"] + ("" if main else "x")
            art = job["artifact"]
            name = job["name"]
            scenario = job["label"][2:]
            step = int(job["step"])
            path = ROOT / "final" / b / art
            a = json.loads((path / "record.json").read_text())
            post = ROOT / "post" / b / art
            audit = json.loads((post / "rows.json").read_text())
            ids = {k: job[k] for k in HEADER[:6]}
            meta = dict(
                artifact=art,
                branch=b[0],
                replicate=job["replicate"],
                name=name,
                scene=scenario,
                step=step,
                before_event=int(int(job["t0_us"]) < history[job["label"]]),
                progress_ok=a["progress_ok"],
            )
            r = a["results"]
            check(
                all(
                    job[k] == a["input"][k]
                    for k in ("name", "artifact", "replicate", "near", "path_sha")
                ),
                art,
            )
            if main:
                six_now = six[(job["session"], job["step"])]
                check(len(six_now) == 6, (name, len(six_now)))
                chosen = next(q for q in six_now if q["win"] == "1")
                with np.load(post / "frames.npz") as frames:

                    def first(x):
                        f = np.flatnonzero(x[1:])
                        return int(f[0] + 1) if len(f) else 0

                    hit = first(frames["P_native_hit"])
                    road = first(frames["P_native_road"])
                cc = clock[name]
                err = max(
                    abs(r[k][x] - float(cc[k + "_" + x]))
                    for k in ("P", "G", "Z0")
                    for x in ("F", "V", "comfort")
                )
                check(err < 1e-7, art + " clock")
                hist.append(
                    dict(
                        **meta,
                        clock_error=err,
                        native_collision=hit,
                        baseline_collision=chosen["native_collision"],
                        road=road,
                        baseline_road=chosen["native_offroad"],
                        match=int(
                            (hit, road)
                            == (
                                int(chosen["native_collision"]),
                                int(chosen["native_offroad"]),
                            )
                        ),
                        all_six_contact=sum(
                            int(q["native_collision"]) > 0 for q in six_now
                        ),
                        all_six_buffer=sum(int(q["first_c"]) > 0 for q in six_now),
                        first_history_us=history[job["label"]]
                        if history[job["label"]] < 10**20
                        else "NA",
                    )
                )
            times = a["times"]
            t = {**times}
            t.update(
                stage1=float(r2[art]["total_ms"]),
                stage1_solve=float(r2[art]["solve_ms"]),
                snapshot=float(ref[name]["env_ms"]),
                sdk=audit["OUT"]["prep_sdk_ms"],
                post=audit["elapsed"],
                rss_kib=a["rss_kib"],
            )
            t["main_dp"] = t["T_base_dp"]
            t["enhance"] = t.get("T_strong_dp", 0) + t.get("T_strong_check", 0)
            t["checks"] = t["T_base_check"] + t.get("T_strong_check", 0)
            t["st_only"] = t["world"] + t["parent"] + t["G_total"] + t["sdk"]
            t["end_to_end_estimate"] = t["snapshot"] + t["stage1"] + t["st_only"]
            runtime.append(dict(**meta, **t))
            for k, vals in a["metrics"].items():
                search.append(
                    dict(
                        **meta,
                        axis=k,
                        **{
                            ("spacing" if j == "step" else j): v
                            for j, v in vals.items()
                        },
                    )
                )
            for tag in ["Tnew", "ZTnew", "Treject", "ZTreject"]:
                if r.get(tag):
                    reject.append(dict(**meta, mode=tag, **r[tag]))
            for mode in MAIN if main else EXTRA:
                raw = r[mode]
                entry = dict(
                    **ids,
                    mode=mode,
                    progress_ok=a["progress_ok"],
                    p_ref=a["p_ref"] if a["progress_ok"] else "NA",
                )
                if not raw:
                    reason = "no_eligible_" + mode
                    entry.update(
                        status="NO_SOLUTION",
                        reason=reason,
                        source="NONE",
                        **{key: "NA" for key in HEADER[12:]},
                    )
                    dis = r.get(mode + "reject")
                    fails.append(
                        dict(
                            **meta,
                            mode=mode,
                            reason=reason,
                            best_rejected=dis and dis["plan_hash"],
                            constraints=dis and dis["reject"],
                        )
                    )
                    gate.append(entry)
                    continue
                auditrow = audit[mode]
                flat = {k: v for k, v in auditrow.items() if k not in ("sdk", "dense")}
                dense = auditrow["dense"]
                entry.update(
                    status="OK",
                    **{k: raw[k] for k in ["source", "reason"] + HEADER[12:28]},
                    dense_review=dense["dense_review"],
                    **{k: flat[k] for k in HEADER[-3:]},
                )
                gate.append(entry)
                item = dict(**meta, mode=mode)
                decision = (
                    r["T"]["source"]
                    if mode == "OUT" and raw["source"] == "T"
                    else raw["source"]
                )
                motion.append(dict(**item, **dense))
                native.append(dict(**item, **flat, **auditrow["sdk"]))
                all_data = dict(
                    **item,
                    method=decision,
                    **raw,
                    **flat,
                    **{"dense_" + k: v for k, v in dense.items()},
                    dense_review=dense["dense_review"],
                )
                result.append(all_data)
                if mode == "OUT" and (
                    flat["native_road_fail"]
                    or flat["body_road_fail"]
                    or dense["dense_review"]
                ):
                    review.append(all_data)
                if (
                    scenario == "S5"
                    and (
                        (b[0] == "D" and 40 <= step <= 52)
                        or (b[0] == "E" and 44 <= step <= 46)
                    )
                    or name == "B-S2-110"
                    or (scenario == "S4" and 9 <= step <= 66)
                ):
                    special.append(all_data)
            trace.append(
                dict(
                    **meta,
                    candidates=a["candidates"],
                    seed=a["input"]["seed"],
                    near=a["input"]["near"],
                    c=a["input"]["c"],
                    final=entry["plan_hash"],
                    path_sha=job["path_sha"],
                )
            )
    check(len(gate) == 9408, "gate count")
    write("gate", gate, HEADER)
    for name, seq in [
        ("modes", result),
        ("dense", motion),
        ("native", native),
        ("failures", fails),
        ("timings", runtime),
        ("best_alternatives", reject),
        ("historical_check", hist),
        ("search", search),
        ("lineage", trace),
        ("OUT_review", review),
        ("cases", special),
    ]:
        write(name, seq)
    print(
        "gate",
        len(gate),
        "ok",
        len(result),
        "failures",
        len(fails),
        "P reference",
        Counter(r["match"] for r in hist),
    )
    print(
        "review",
        len(review),
        Counter(
            (r["branch"], r["native_road_fail"], r["body_road_fail"], r["dense_flags"])
            for r in review
        ),
    )
    for b in "ED":
        a = [r for r in hist if r["scene"] == "S4" and r["branch"] == b]
        print(
            b,
            "S4 six contacts 9-60, buffers 12-60",
            sum(r["all_six_contact"] == 6 and 9 <= r["step"] <= 60 for r in a),
            sum(r["all_six_buffer"] == 6 and 12 <= r["step"] <= 60 for r in a),
        )


if __name__ == "__main__":
    collect()
