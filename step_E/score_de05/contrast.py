"""Post-seal only. Compare input reproducibility and road-event counterfactuals at fixed DE05 positions."""

import numpy as np
from report import ROOT, AR, ORDER, read, rows, write, check
from verify import number


def qa(label):
    old, new = AR / "closed_loop" / label, ROOT / label
    a, b = [read(d / "evidence/setup/verified.json") for d in (old, new)]
    changed = [k for k in a if a[k] != b[k]]
    invariant = (
        "source_revision",
        "asset_sha256",
        "requested_seed",
        "replicate_id",
        "expected",
        "common",
        "clip",
        "images",
        "configs",
        "patch_sha256",
        "capture_sha256",
        "model_cache",
        "mode",
        "group",
    )
    check(all(a[k] == b[k] for k in invariant), (label, changed))
    x, y = [read(d / "evidence/live/start.json") for d in (old, new)]
    check(
        all(x[k] == y[k] for k in ("clock", "mode", "group", "offset", "size")), label
    )
    pilot = [rows(d / "pilot.csv") for d in (old, new)]
    with np.load(old / "proposals.npz") as v, np.load(new / "proposals.npz") as w:
        delta = {}
        for k in ("control", "rig", "t", "x", "r"):
            u, z = v[k], w[k]
            check(u.shape == z.shape, k)
            dif = np.abs(u.astype(float) - z.astype(float)).reshape(len(u), -1).max(1)
            delta[k + "_max_abs0"] = float(dif[0])
            delta[k + "_first_diff"] = next((i for i, f in enumerate(dif) if f), None)
        delta["same_six_nodes"] = int(
            (
                (v["x"] == w["x"]).all((1, 2, 3)) & (v["r"] == w["r"]).all((1, 2, 3, 4))
            ).sum()
        )
    for name in ("parent_idx", "p_hash", "out_hash"):
        delta[name + "_first_diff"] = next(
            (
                i
                for i, (a1, a2) in enumerate(zip(*pilot, strict=True))
                if a1[name] != a2[name]
            ),
            None,
        )
    return dict(
        label=label,
        old_session=x["scope"]["session"],
        new_session=y["scope"]["session"],
        changed_setup="|".join(changed),
        same_clock=1,
        same_calibration=1,
        same_configs=1,
        seed=b["requested_seed"],
        **delta,
    )


def rescore(label):
    path = ROOT / label
    f = rows(path / "trace_index.csv")
    steps = rows(path / "decisions.csv")
    clock = rows(path / "pilot.csv")
    with np.load(path / "traces.npz") as z:
        road = z["road"]
        box = z["box_r"]
        mask = z["rm"] == 0
    grid = (road <= 0.5) & mask
    geom = (box <= 0.5) & mask
    n = grid.sum(1)
    k = np.where(n, grid.argmax(1) + 1, 0)
    p = np.where(grid, np.maximum(0.0, 0.5 - box), 0.0)
    penalty = p / (p + 0.5)
    risk = (
        np.where(n, (65 - k) / 64, 0) + n / 64 + penalty.max(1) + penalty.mean(1)
    ) * 0.25
    # If the legacy physical-contact guard would raise, omit the hypothetical decision.
    physical = ((box <= 0) & mask & ~grid).any(1)

    def old(j):
        row = f[j]
        c, r = float(row["risk_c"]), risk[j]
        if c > 0:
            return 5 - 5 * (2 * c + r) / 3 if r else 10 - 5 * c
        return 60 - 40 * r if r else 80 + 20 * float(row["Q"])

    out = []
    for i, d in enumerate(steps[:-1]):
        edge = int(clock[i]["edge_idx"])
        first = int(d["raw_row"]) - int(d["parent_idx"])
        nodes = list(range(first, first + 6))
        check(
            all(f[j]["key"] == "SDK" and int(f[j]["step"]) == i for j in nodes), label
        )
        u = int(d["raw_row"])
        row = dict(
            label=label,
            step=i,
            parent=u - first,
            parent_grid=int(n[u]),
            parent_geom=int(geom[u].sum()),
            parent_first_grid=k[u],
            parent_first_geom=f[u]["first_r"],
            parent_s_old=old(u),
            parent_s_new=f[u]["S"],
            trigger_disagrees=int(bool(n[u]) != bool(geom[u].any())),
            sdk_physical_missing=int(physical[nodes].sum()),
        )
        if not physical[nodes].any():
            v = max(
                nodes,
                key=lambda j: (
                    number(f[j]["F"]),
                    old(j),
                    float(f[j]["Q"]),
                    j - first == edge,
                    -j,
                ),
            )
            row.update(legacy_parent=v - first, change_six=int(u != v))
        if label[0] in "DE":
            end = int(steps[i + 1]["raw_row"]) - int(steps[i + 1]["parent_idx"])
            valid = [
                j
                for j in range(first + 6, end)
                if f[j]["eligible"] == "1" and f[j]["key"] != "P"
            ]
            row.update(
                eligible_on_axis=len(valid), missing_physical=int(physical[valid].sum())
            )
            if valid and not physical[valid].any():

                def tie(j):
                    return float(f[j]["Q"]), f[j]["key"] in ("G", "Z0"), -j

                a = max(valid, key=lambda j: (old(j), *tie(j)))
                b = max(valid, key=lambda j: (float(f[j]["S"]), *tie(j)))
                check(
                    f[b]["plan_hash"] == f[int(d["option_row"])]["plan_hash"],
                    ("review order", label, i),
                )
                row.update(
                    legacy_option=a,
                    body_option=b,
                    axis_switch=int(f[a]["plan_hash"] != f[b]["plan_hash"]),
                    old_s64=f[a]["end_s"],
                    new_s64=f[b]["end_s"],
                    old_key=f[a]["key"],
                    new_key=f[b]["key"],
                    grid_old=n[a],
                    geom_old=geom[a].sum(),
                    grid_new=n[b],
                    geom_new=geom[b].sum(),
                    old_before=old(a),
                    old_after=f[a]["S"],
                    new_before=old(b),
                    new_after=f[b]["S"],
                )
        out.append(row)
    return out


def main():
    labels = [l for l in ORDER if (ROOT / l / "export.json").exists()]
    write("initial_comparison", [qa(l) for l in labels])
    write("same_pool_DE05", [r for l in labels for r in rescore(l)])


if __name__ == "__main__":
    main()
