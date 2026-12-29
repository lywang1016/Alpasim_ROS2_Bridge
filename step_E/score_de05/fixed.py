"""Re-score an immutable, independently matched pool without invoking either search."""

from collections import defaultdict
from pathlib import Path
import csv
import os
import numpy as np
import scoring as sc
from independent import check, close, metrics, quality

K, O, AR = [Path(os.environ[n]) for n in ("K", "O", "AR")]
OUT = O / "fixed"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    rows = read(K / "fixtures/S5_index.csv")
    with np.load(K / "fixtures/S5_inputs.npz") as ar:
        a = dict(ar)
    n = len(rows)
    by_step = defaultdict(list)
    for i, r in enumerate(rows):
        check(int(r["fixture_row"]) == i, i)
        by_step[r["label"], int(r["step"])].append(i)
    check(n == 12035 and len(by_step) == 224, "count")
    for label in ("D-S5", "E-S5"):
        d = AR / "closed_loop" / label
        traces = read(d / "trace_index.csv")
        ids = [i for i, r in enumerate(rows) if r["label"] == label]
        orig = [int(rows[i]["original_row"]) for i in ids]
        eligible = [
            int(r["row"])
            for r in traces
            if r["key"] not in ("P", "SDK") and r["eligible"] == "1"
        ]
        check(orig == eligible, (label, len(orig), len(eligible)))
        for i, j in zip(ids, orig, strict=True):
            rec = traces[j]
            check(
                rec["ranked"] == rec["F"] == rec["known"] == "1"
                and all(
                    rows[i][k] == rec[k]
                    for k in (
                        "step",
                        "key",
                        "index",
                        "plan_hash",
                        "Q",
                        "end_s",
                        "comfort",
                        "progress",
                    )
                )
                and rec["S"] == rows[i]["S_DE04"],
                (label, i, j),
            )
        with np.load(d / "traces.npz") as ar:
            for k in a:
                np.testing.assert_array_equal(ar[k][orig], a[k][ids])
        print("DE04 source exact", label, len(ids))

    def col(k):
        return np.array([float(r[k]) for r in rows])

    q = col("Q")
    check(not a["rm"].any() and not a["om"].any(), "coverage")
    close(
        q,
        quality(a, np.ones(n, bool), np.zeros(n), col("progress"), col("comfort")),
        "Q",
    )
    c = sc.exposure(a["obs"] <= 0.5, a["box_o"])
    r = sc.road_exposure(a["box_r"], n)
    old = sc.exposure(a["road"] <= 0.5, a["box_r"])
    old_s = sc.total(c, old, q)
    close(old_s, col("S_DE04"), "old")
    new = sc.total(c, r, q)
    result = dict(
        hit_r=a["box_r"] <= 0.5,
        first_r=r.first,
        ticks_r=r.ticks,
        peak_r_m=r.peak_m,
        integral_r_m_sec=r.integral_m_sec,
        risk_r=r.risk,
        S=new,
    )
    independent = metrics(a, q)
    for k in result.keys() - {"hit_r"}:
        close(result[k], independent[k], k)
    np.savez_compressed(OUT / "production.npz", **result)
    write(
        "options.csv",
        [
            row
            | dict(
                grid_ticks=old.ticks[i],
                geom_ticks=r.ticks[i],
                risk_c=c.risk[i],
                road_old=old.risk[i],
                road_new=r.risk[i],
                S_DE05=new[i],
            )
            for i, row in enumerate(rows)
        ],
    )
    pairs = []
    for (label, t), ids in by_step.items():

        def best(score):
            return max(
                ids,
                key=lambda i: (
                    score[i],
                    q[i],
                    rows[i]["key"] in ("G", "Z0"),
                    -int(rows[i]["original_row"]),
                ),
            )

        u, v = best(old_s), best(new)
        refs = [
            i for i in ids if rows[i]["key"] == "G" and old.ticks[i] and not r.ticks[i]
        ]
        check(len(refs) <= 1, "G")
        data = dict(
            label=label,
            step=t,
            n=len(ids),
            change=int(rows[u]["plan_hash"] != rows[v]["plan_hash"]),
            ref=int(bool(refs)),
            restore=int(
                any(rows[v]["plan_hash"] == rows[j]["plan_hash"] for j in refs)
            ),
        )
        for tag, i in [("old", u), ("new", v)]:
            data.update(
                {
                    tag + "_" + k: rows[i][k]
                    for k in ("original_row", "plan_hash", "key", "end_s")
                }
            )
            data.update(
                {
                    tag + "_" + k: x[i]
                    for k, x in dict(
                        grid=old.ticks, geom=r.ticks, S4=old_s, S5=new
                    ).items()
                }
            )
            if t in (0, 100):
                print(
                    label,
                    t,
                    tag,
                    rows[i]["original_row"],
                    rows[i]["end_s"],
                    old.ticks[i],
                    r.ticks[i],
                    old_s[i],
                    new[i],
                )
        pairs.append(data)
    write("winners.csv", pairs)
    for label, count in [("D-S5", 90), ("E-S5", 89)]:
        sub = [r for r in pairs if r["label"] == label]
        changes = sum(r["change"] for r in sub)
        mean = [
            np.mean([float(r[tag + "_end_s"]) for r in sub]) for tag in ("old", "new")
        ]
        print(label, changes, mean)
        check(len(sub) == 112 and changes == count, label)
    g = [sum(r[k] for r in pairs) for k in ("restore", "ref")]
    check(g == [144, 146], g)
    print("PASS", n, len(pairs), "G restored", g)


if __name__ == "__main__":
    main()
