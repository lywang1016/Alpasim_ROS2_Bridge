"""Read-only package check and full score replay using only Python 3.11+ and NumPy."""

import csv, gzip, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "helpers"))
from replay import replay, write_table


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def read_table(root, name):
    with (root / (name + ".csv")).open(newline="", encoding="utf-8-sig") as fd:
        return list(csv.DictReader(fd))


def key(z):
    return z["run"], int(z["step"]), int(z["t0_us"])


def check_tree(root):
    manifest = (root / "SHA256SUMS").read_text().splitlines()
    expected = {line[66:]: line[:64] for line in manifest}
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(
        len(expected) == len(manifest) and set(expected) == files - {"SHA256SUMS"}, "package members"
    )
    for name, digest in expected.items():
        require(sha(root / name) == digest, name)
    return len(files)


def check_signals(root, idx, data):
    result = np.zeros((len(idx), 6, 64, 2), bool)
    with gzip.open(root / "signals.csv.gz", "rt", newline="") as fd:
        table = csv.reader(fd)
        header = next(table)
        fields = {
            k: header.index(k)
            for k in [
                "native_contact",
                "native_road",
                "obs_mask",
                "road_mask",
                "obs_cap",
                "road_cap",
                "obs_m",
                "road_m",
                "obs_raw",
                "road_raw",
                "obs_buffer",
                "road_buffer",
            ]
        }
        for i, row in enumerate(idx):
            prefix = [row[k] for k in ("run", "step", "t0_us")]
            for k in range(6):
                for t in range(64):
                    rec = next(table)
                    require(
                        rec[:3] == prefix
                        and int(rec[3]) == k
                        and int(rec[4]) == t + 1
                        and int(rec[5]) == int(row["t0_us"]) + (t + 1) * 100000,
                        ("clock", i, k, t),
                    )
                    for j, (layer, native, cap) in enumerate(
                        [("obs", "native_contact", 10), ("road", "native_road", 2)]
                    ):
                        value = data[layer][i, k, t]
                        missing = rec[fields[layer + "_mask"]]
                        bits = [rec[fields[layer + "_" + a]] for a in ["m", "raw", "buffer", "cap"]]
                        flag = rec[fields[native]]
                        if missing == "0":
                            require(
                                0 <= value <= cap
                                and float(bits[0]) == value
                                and int(bits[1]) == (value == 0)
                                and int(bits[2]) == (value <= 0.5)
                                and (bits[3] == "0" or value == cap)
                                and flag in ("0", "1"),
                                ("signal", i, k, t, layer),
                            )
                            result[i, k, t, j] = flag == "1"
                        else:
                            require(
                                j == 0
                                and missing == "1"
                                and np.isnan(value)
                                and bits == ["", "", "", "0"]
                                and not flag,
                                ("mask", i, k, t),
                            )
        require(next(table, None) is None, "excess signals")
    return result


def verify(root):
    files = check_tree(root)
    lock = json.loads((root / "lock.json").read_text())
    require(sha(HERE / "compute.py") == lock["sequence"], "generator changed")
    for path, digest in lock["files"].items():
        require(sha(root / path) == digest, "sealed " + path)
    ix = read_table(root, "tests/a01r_index")
    n = len(ix)
    require(n == len({key(z) for z in ix}) == 1056, "identity")
    with np.load(root / "inputs.npz", allow_pickle=False) as h:
        data = {k: h[k] for k in h.files}
    dec, c = replay(data, ix)
    with tempfile.TemporaryDirectory() as d:
        for name, arr in [("decisions.csv", dec), ("candidates.csv", c)]:
            fn = Path(d) / name
            write_table(fn, arr)
            require(sha(fn) == sha(root / "replay" / name), "different score replay " + name)
    fresh = check_signals(root, ix, data)
    obs = np.isfinite(data["obs"])
    whole = obs.all((1, 2))
    j = np.arange(n)
    a = data["edge_idx"]
    b = np.array([z["winner"] if z["winner"] is not None else -1 for z in dec])
    require(
        np.array_equal(whole, b >= 0) and whole.sum() == 678 and np.isfinite(data["road"]).all(),
        "selection coverage",
    )
    by_sensor = fresh.any(2)
    hit = by_sensor.any(-1)
    eligible = read_table(root, "coverage")
    vec = read_table(root, "vector_check")
    for i, z in enumerate(eligible):
        u = vec[i]
        size = int(z["observed_ticks"])
        require(
            key(ix[i]) == key(u) == key(z)
            and u["differences"] == "-"
            and np.all(obs[i] == (np.arange(64) < size)),
            "evidence link",
        )
        for col, field in enumerate(["hist_v", "hist_road"]):
            flags = "".join("H" if v else "C" if whole[i] or col else "?" for v in by_sensor[i, :, col])
            require(flags == u[field] == u[["old_v", "old_road"][col]], ("vector labels", i, col))
    require(len(vec) == len(eligible) == n, "coverage size")
    primary = np.array([v["primary"] == "1" for v in eligible])
    repeat = data["run"] == "R1"
    require(
        np.array_equal(primary, whole & ~repeat & np.array([z["pre_event"] == "1" for z in vec])),
        "event boundary",
    )
    old = hit[j, a]
    new = hit[j, b]
    opportunity = primary & old & ~hit.all(1)
    unavoidable_set = primary & hit.all(1)
    counts = {}
    for scope, m in [
        ("primary", primary),
        ("first5_complete", whole & ~repeat),
        ("repeat_complete", whole & repeat),
        ("all_complete", whole),
        ("tail", ~whole),
        ("primary_keep", primary & ~old),
        ("primary_opportunity", opportunity),
        ("primary_all_conflict", unavoidable_set),
        ("all", np.ones(n, bool)),
    ]:
        v = next(z for z in read_table(root, "summary") if z["scope"] == scope)
        selected = m & whole
        tab = [int((selected & (old == x) & (new == y)).sum()) for x in [0, 1] for y in [0, 1]]
        require(
            tab == [int(v["T_" + k]) for k in ["CC", "CH", "HC", "HH"]]
            and int(v["eligible"]) == m.sum()
            and int(v["scored"]) == selected.sum(),
            "transitions " + scope,
        )
        for k, label in enumerate(["obstacle", "road"]):
            require(
                int(v["observed_edge_" + label]) == by_sensor[m, a[m], k].sum(),
                "observed windows " + scope,
            )
        counts[scope] = tab
    for filename, mask in [
        ("opportunities", opportunity),
        ("all_conflict", unavoidable_set),
        ("paired", whole),
        ("introduced", whole & np.any((~by_sensor[j, a]) & by_sensor[j, b], axis=1)),
    ]:
        table = read_table(root, filename)
        require([key(z) for z in table] == [key(ix[i]) for i in j[mask]], filename + " identity")
        for z, i in zip(table, j[mask]):
            require((int(z["edge"]), int(z["winner"])) == (a[i], b[i]), filename + " plan")
            for spec, flags in [
                ("obs", fresh[i, :, :, 0]),
                ("road", fresh[i, :, :, 1]),
                ("union", fresh[i].any(-1)),
            ]:
                for name, k in [("edge", a[i]), ("win", b[i])]:
                    actual = z[spec + "_" + name + "_s"]
                    require(
                        float(actual) == (np.argmax(flags[k]) + 1) / 10
                        if flags[k].any()
                        else actual == "NA",
                        "first times",
                    )
    diag = read_table(root, "diagnostics")
    events = read_table(root, "candidate_events")
    require(len(diag) == len(events) == 6 * n, "diagnostic rows")
    for i, (q, event, plan) in enumerate(zip(diag, events, c)):
        require(
            key(q) == key(event) == key(plan)
            and int(q["idx"]) == int(event["idx"]) == i % 6
            and int(q["F"]) == plan["F"]
            and abs(float(q["V"]) - plan["V"]) < 1e-8,
            "dynamics",
        )
    cases = read_table(root, "figures/index")
    for row in cases:
        with (root / "figures" / row["file"]).open("rb") as f:
            require(f.read(8) == b"\x89PNG\r\n\x1a\n", "figure")
    return dict(
        status="PASS",
        files=files,
        decisions=n,
        plans=len(c),
        poses=int(fresh.size // 2),
        paired=int(whole.sum()),
        dynamics_pass=sum(z["F"] for z in c),
        transitions_CC_CH_HC_HH=counts,
        figures=len(cases),
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]).resolve()), indent=2))
