"""Rebuild the R2 decision tables from sealed CSV and trace evidence, without any SDK."""

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RULES = ("native", "body")
KEYS = "label session step t0_us sent sha256 obs_sha".split()


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        w.writeheader()
        w.writerows(data)


def only(r, keys):
    return {k: r[k] for k in keys}


def unique(items, field="artifact"):
    index = {r[field]: r for r in items}
    if len(index) != len(items):
        raise ValueError("duplicate " + field)
    return index


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def audited(folder):
    check(sha(folder / "review.csv") == (folder / "REVIEWED").read_text(), folder)
    a = unique(read(folder / "review.csv"))
    b = unique(read(folder / "sweep.csv"))
    check(a.keys() == b.keys(), "sweep keys")
    for key, r in a.items():
        t = b[key]
        for p in RULES:
            check(
                r[p + "_anchor"] == t[p + "_anchor"]
                and int(r[p + "_hit"]) <= int(t[p + "_hit"]),
                key,
            )
        r.update(t)
    return a


def perf(rows):
    out = dict(n=len(rows))
    for col in ("solve_ms", "load_ms", "search_ms", "guard_ms", "final_ms", "total_ms"):
        a = np.array([float(r[col]) for r in rows])
        for q in (50, 95, 99, 100):
            out[col + "_p" + str(q)] = float(np.percentile(a, q))
        out[col + "_over100"] = int((a > 100).sum())
    for k in ("trials", "valid", "repair"):
        out[k] = sum(int(r[k]) for r in rows)
    out["repair_runs"] = sum(int(r["repair"]) > 0 for r in rows)
    out["repair_selected"] = sum(r["chosen_kind"] == "repair" for r in rows)
    return out


def summarize(group, items):
    row = dict(group=group, n=len(items))
    for k in ("optimized", "zero", "original", "invalid"):
        row[k] = sum(x["output_kind"] == k for x in items)
    for p in RULES:
        c = Counter(x[p + "_class"] for x in items)
        for k in ("clear", "start", "unavoidable", "unresolved", "invalid"):
            row[p + "_" + k] = c[k]
        for k in ("hit", "again", "new"):
            row[p + "_" + k] = sum(int(x[p + "_" + k]) for x in items)
    for key in (
        "margin_hit",
        "audit_margin_anchor",
        "audit_margin_hit",
        "audit_margin_again",
        "audit_vector_hit",
        "audit_static_hit",
        "audit_response_flag",
        "new_static",
        "steer_up",
        "gap_gain",
        "gain_steer_up",
        "gain_abs_up",
        "improved_vs_last",
        "lost_lowest",
    ):
        row[key] = sum(int(x[key]) for x in items)
    row["later_buffer"] = sum(
        x["audit_margin_anchor"] == "0" and x["audit_margin_hit"] == "1" for x in items
    )
    row["buffer_recovered"] = sum(bool(x["audit_margin_return_s"]) for x in items)
    row["buffer_clear_body"] = sum(
        x["body_hit"] == "0" and x["audit_margin_hit"] == "1" for x in items
    )
    for k in ("margin", "vector", "native", "body"):
        row[k + "_m"] = sum(float(x["audit_" + k + "_length"]) for x in items)
    return row


def overview(tag, data):
    a = dict(tag=tag, n=len(data))
    for p in RULES:
        for k in ("anchor", "hit", "again"):
            a[p + "_" + k] = sum(int(r[p + "_" + k]) for r in data)
        a[p + "_fail"] = sum(
            r[p + "_again"] == "1" or (r[p + "_hit"] == "1" and r[p + "_anchor"] == "0")
            for r in data
        )
        a[p + "_max_exit"] = (
            max(float(x[p + "_return_s"] or 0) for x in data if x[p + "_anchor"] == "1")
            if a[p + "_anchor"]
            else ""
        )
        a[p + "_exposure"] = sum(float(r[p + "_length"]) for r in data)
    for k in (
        "min_gap",
        "near_shift",
        "near_steer",
        "near_dk",
        "kmax_direct",
        "J",
        "solve_ms",
        "repair",
    ):
        vals = [float(x[k]) for x in data if x.get(k)]
        if vals:
            a[k + "_mean"] = float(np.mean(vals))
            a[k + "_max"] = max(vals)
            a[k + "_p50"], a[k + "_p95"] = np.percentile(vals, [50, 95])
    for k in ("response_flag", "unverified", "margin_hit", "static_hit"):
        a[k] = sum(int(x[k]) for x in data)
    return a


def trace(folder, r):
    f = folder / "trials" / (r["artifact"] + ".json.gz")
    check(sha(f) == r["trace_sha"], f)
    data = json.loads(gzip.decompress(f.read_bytes()))
    return {k: v for k, v in data.items() if not k.endswith("_ms")}


def generate(src, out):
    ev = src / "evidence"
    tab = out / "tables"
    tab.mkdir()
    header = (src / "tests/audit/gate_header.csv").read_text().strip().split(",")
    refs = audited(ev / "refs") | audited(ev / "oldextra")
    oldrows = read(ev / "e01_main.csv") + read(ev / "e01_extra.csv")
    prev = {
        f"{x['label']}-{int(x['step']):03d}-e01-s{x['replicate']}": x
        for x in oldrows
        if x["status"] == "ok"
    }
    best = defaultdict(lambda: float("inf"))
    for r in read(ev / "e01_iterations.csv"):
        best[r["artifact"]] = min(best[r["artifact"]], float(r["best_sample"]))
    lost = []
    for key, r in prev.items():
        refs[key].update(J=r["best_J"], solve_ms=r["ms"])
        if r["replicate"] == "0":
            low = best[r["artifact"]]
            lost.append(
                dict(
                    key=key,
                    best_sample=low,
                    output=r["best_J"],
                    lost=int(low < float(r["best_J"]) - 1e-10),
                )
            )
    write(tab / "e01_cache.csv", lost)
    roster = unique(read(ev / "roster.csv"), "name")
    native_depth = unique(read(ev / "native_depth.csv"))
    failures = []
    allruns = []
    for mode in ("main", "extra", "compare", "knots_final", "smoke"):
        f = ev / mode
        check(sha(f / "runs.csv") == (f / "SEALED").read_text(), mode)
        allruns.append(unique(read(f / "runs.csv")))
    main, extra, compare, knots, smoke = allruns
    smokecheck = []
    for k, x in smoke.items():
        clean = [a for a in x if not a.endswith("_ms") and a != "trace_sha"]
        check(
            only(x, clean) == only(main[k], clean)
            and trace(ev / "smoke", x) == trace(ev / "main", main[k]),
            k,
        )
        smokecheck.append(
            dict(
                artifact=k,
                path=x["path_sha"],
                n_fields=len(clean),
                identity=1,
                all_trials=1,
            )
        )
    write(tab / "smoke.csv", smokecheck)
    aud = audited(ev / "main") | audited(ev / "extra")
    check(
        len(main) == 1120
        and len(extra) == 896
        and len(aud) == 2016
        and len(smoke) == 46,
        "counts",
    )
    pools = defaultdict(list)
    for x in [*refs.values(), *aud.values()]:
        pools[x["name"]].append(x)
    final = []
    paired = []
    gate = []
    for k, r in (main | extra).items():
        a = aud[k]
        n = r["name"]
        z = refs[n + "-zero-s0"]
        raw = refs[n + "-original-s0"]
        old = refs.get(n + "-e01-s" + r["replicate"])
        check(only(roster[n], KEYS) == only(r, KEYS), n)
        verified = (
            not any(
                int(a[f]) for f in ("unverified", "mixed", "suspect", "anchor_fail")
            )
            and float(a["kmax_direct"]) <= 0.35000001
            and float(a["max_ds"]) <= 0.05000001
            and float(r["max_offset"]) <= 1.50000001
        )
        entry = only(r, KEYS + ["replicate", "config_id", "output_kind", "margin_hit"])
        entry.update(
            verified=int(verified),
            new_static=int(a["static_hit"] == "1" and raw["static_hit"] == "0"),
        )
        classes = {}
        for p in RULES:
            b = raw[p + "_anchor"]
            check(all(x[p + "_anchor"] == b for x in pools[n]), "initial pose " + n)
            hit = a[p + "_hit"]
            again = a[p + "_again"]
            # An independently verified feasibility witness may be the returned trial itself.
            safe = [
                x["artifact"]
                for x in pools[n]
                if x[p + "_anchor"]
                == x[p + "_hit"]
                == x["unverified"]
                == x["static_hit"]
                == x["suspect"]
                == "0"
                and float(x["kmax_direct"]) <= 0.35000001
            ]
            entry.update(
                {
                    p + "0": b,
                    p + "_hit": hit,
                    p + "_again": again,
                    p + "_safe_ref": int(bool(safe)),
                    p + "_proof": "",
                }
            )
            status = "clear"
            if not verified:
                status = "invalid"
            elif again == "1" or (hit == "1" and (b == "0" or safe)):
                status = "unresolved"
            elif b == "1":
                status = "start"
            classes[p + "_class"] = status
            classes[p + "_new"] = int(raw[p + "_hit"] == "0" and hit == "1")
            classes[p + "_witness"] = safe[0] if safe else ""
        gate.append(only(entry, header))
        gain = float(a["min_gap"]) - float(z["min_gap"])
        shift = float(a["near_shift"]) - float(z["near_shift"])
        diff = float(a["near_steer"]) - float(z["near_steer"])
        code = (
            "minimum feasible J"
            if r["selected"] == r["feasible_id"]
            else "initial contact recovery"
        )
        q = {
            **r,
            **entry,
            **classes,
            **{"audit_" + field: value for field, value in a.items()},
            **{
                "native_" + field: value
                for field, value in native_depth.get(k, {}).items()
                if field != "artifact"
            },
            "snapshot": roster[n]["source"],
            "arc_ratio": float(a["arc"]) / float(r["parent_arc"]),
            "start_rear_x": 0,
            "start_rear_y": 0,
            "start_yaw": 0,
            "selection": code,
            "improved_vs_last": int(float(r["last_J"]) - float(r["best_J"]) > 1e-10),
            "lost_lowest": int(float(r["diff_J"]) > 1e-10),
            "gap_gain_m": gain,
            "steer_delta": shift,
            "abs_delta": diff,
            "gap_gain": int(gain > 1e-8),
            "steer_up": int(shift > 1e-8),
            "gain_steer_up": int(gain > 1e-8 and shift > 1e-8),
            "gain_abs_up": int(gain > 1e-8 and diff > 1e-8),
        }
        final.append(q)
        if (
            r["output_kind"] != "optimized"
            or r["fit_fix"]
            or not verified
            or any(classes[p + "_class"] != "clear" for p in RULES)
        ):
            failures.append(q)
        four = only(
            q,
            [
                "artifact",
                "name",
                "replicate",
                "label",
                "step",
                "output_kind",
                "zero_J",
                "J",
                "native_new",
                "body_new",
                "gap_gain_m",
                "steer_delta",
                "abs_delta",
            ],
        )
        for v, x in (("original", raw), ("zero", z), ("e01", old), ("r2", a)):
            if x:
                four.update(
                    {
                        v + "_" + field: val
                        for field, val in x.items()
                        if field not in ("name", "variant", "replicate")
                    }
                )
            else:
                check(n == "B-S2-110", "historical output missing")
                four["e01_artifact"] = "REJECTED irregular parent tangent"
        paired.append(four)
    write(out / "gate.csv", gate)
    write(tab / "main.csv", final[:1120])
    write(tab / "extra.csv", final[1120:])
    write(tab / "s5.csv", [x for x in final if x["label"].endswith("S5")])
    write(tab / "exceptions_and_retained.csv", failures)
    write(tab / "four_way.csv", paired)
    groups = {
        "main": final[:1120],
        "extra": final[1120:],
        "all": final,
        "s5": [x for x in final if x["label"].endswith("S5")],
    }
    for r in final:
        for name in (
            "s" + r["replicate"] + "_" + r["label"],
            ("main" if r["replicate"] == "0" else "extra") + "_" + r["label"][0],
        ):
            groups.setdefault(name, []).append(r)
        if r["label"].endswith("S5"):
            groups.setdefault("S5_s" + r["replicate"], []).append(r)
    write(tab / "acceptance.csv", [summarize(g, v) for g, v in groups.items()])
    write(tab / "timing.csv", [dict(group=g, **perf(v)) for g, v in groups.items()])
    for name, fields in {
        "steering": "gap_gain_m steer_delta abs_delta audit_near_shift audit_near_steer audit_initial_steer audit_state_steer audit_near_dk audit_near_steer_rate audit_response_samples audit_response_excess audit_v0 kmax audit_kmax_direct",
        "sampling": "audit_n audit_max_ds audit_fine audit_max_gap_error audit_uncertain audit_extra audit_extra_max_ds audit_center_dist audit_initial_lane audit_lane_link audit_anchor_max audit_zmax audit_unverified audit_native_64 audit_native_eq audit_native_05 native_hit audit_body_64 audit_body_eq audit_body_05 body_hit margin_hit audit_margin_hit audit_vector_hit",
        "progress": "parent_arc new_arc audit_arc arc_ratio endpoint_err end_shift max_offset audit_worst audit_peak audit_min_gap audit_body_return_s audit_native_return_s audit_margin_return_s",
        "risk": "native0 native_hit native_again native_new body0 body_hit body_again body_new new_static margin_hit audit_margin_anchor audit_margin_hit audit_margin_return_s audit_margin_again audit_margin_length audit_vector_length audit_margin_intervals audit_vector_intervals",
        "attempts": "zero_J last_J best_J best_feasible J diff_J trials valid repair lowest_id selected feasible_id chosen_kind selection search_ms guard_ms final_ms solve_ms total_ms",
    }.items():
        write(
            tab / (name + ".csv"),
            [
                only(r, ["artifact", "label", "step", "replicate"] + fields.split())
                for r in final
            ],
        )

    comp = audited(ev / "compare") | audited(ev / "knots_final")
    comparison = []
    for key, r in (compare | knots).items():
        x = comp[key]
        previous = prev[r["name"] + "-e01-s" + r["replicate"]]
        if r["variant"] == "seen":
            check(float(r["last_J"]) == float(previous["best_J"]), key)
            check(previous["seed"] == r["seed"], "old seed")
            comparison.append(
                dict(
                    refs[
                        previous["artifact"].split("-r")[0] + "-e01-s" + r["replicate"]
                    ]
                )
            )
        if r["variant"] == "r8":
            check(r["path_sha"] == (main | extra)[key]["path_sha"], "different R2 path")
        comparison.append(
            {
                **x,
                **{k: v for k, v in r.items() if k not in x},
                "grid_margin": r["margin_hit"],
            }
        )
    write(tab / "comparison.csv", comparison)
    summaries = []
    for variant in ["e01", "seen", "near", "guard", "r8", "r16", "r32", "h1", "h15"]:
        a = [r for r in comparison if r["variant"] == variant]
        if len(a) == 264:
            summaries.append(
                overview("S5_" + variant, [r for r in a if r["replicate"] == "0"])
            )
        keyrows = [
            r
            for r in a
            if int(r["name"].split("-")[-1])
            in (range(36, 42) if r["name"][0] == "B" else range(42, 46))
        ]
        check(len(keyrows) == 50, "key repeats " + variant)
        summaries.append(overview("key_" + variant, keyrows))
    for v in ("original", "zero", "e01"):
        summaries.append(
            overview(
                "main_" + v,
                [
                    x
                    for x in refs.values()
                    if x["variant"] == v and x["replicate"] == "0"
                ],
            )
        )
    summaries.append(
        overview("main_r2", [x for x in aud.values() if x["replicate"] == "0"])
    )
    write(tab / "ablation.csv", summaries)
    print(
        "Rebuilt",
        len(gate),
        "gate records,",
        len(comparison),
        "comparisons,",
        sum(int(x["lost"]) for x in lost),
        "E01 missed samples",
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
