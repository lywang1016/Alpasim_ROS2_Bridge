"""Audit traffic-sample spacing separately from native replay tick completeness."""

from .local import DT_US, RUNS, F, G, get_source, load, np, require, write
from .source import NativeReplay


def audit():
    result = []
    gaps = []
    for r in RUNS:
        clock, obj, _, info = get_source(r)
        catalogue = NativeReplay(obj, clock).catalog
        refs = load(F / "cache" / (r + ".npz"))
        for j, o in enumerate(catalogue):
            key = o["key"]
            tr = obj[key].trajectory
            stamps = tr.timestamps_us.astype("int64")
            missing = np.diff(stamps)
            ticks = clock.first + DT_US * np.arange(clock.intervals + 65)
            ok = (stamps[0] <= ticks) & (ticks <= stamps[-1])
            require(np.array_equal(ok, np.isfinite(refs["actors"][:, j, 0])), "track support")
            result.append(
                {k: v for k, v in o.items() if k != "size"}
                | dict(
                    run=r,
                    idx=j,
                    length=o["size"][0],
                    width=o["size"][1],
                    height=o["size"][2],
                    t_first_s=(stamps[0] - clock.first) / 1e6,
                    t_last_s=(stamps[-1] - clock.first) / 1e6,
                    grid_samples=ok.sum(),
                    recorded_median_us=np.median(missing) if len(missing) else None,
                    gaps_gt_250ms=int((missing > 250000).sum()),
                )
            )
            for a in np.flatnonzero(missing > 250000):
                left, right = stamps[a : a + 2]
                between = (left < ticks) & (ticks < right)
                gaps.append(
                    dict(
                        run=r,
                        actor=key,
                        idx=j,
                        static=o["static"],
                        left_us=left,
                        right_us=right,
                        left_s=(left - clock.first) / 1e6,
                        right_s=(right - clock.first) / 1e6,
                        span_s=missing[a] / 1e6,
                        interpolated_ticks=between.sum(),
                        inside_common=between[: clock.nodes].sum(),
                        displacement_m=np.linalg.norm(tr.positions[a + 1] - tr.positions[a]),
                    )
                )
    write(G / "tracks.csv", result)
    write(G / "wide_spacings.csv", gaps)
    print(len(result), len(gaps), max(gaps, key=lambda z: z["span_s"]))


if __name__ == "__main__":
    audit()
