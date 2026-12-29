#!/usr/bin/env python3
"""Portable, offline-only checks. Run with Python 3.12, NumPy and SciPy."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audit"))
from check_pilot import check, read, require
from compare import pairs, METRICS


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    listed = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        require(name not in listed and sha(ROOT / name) == h, ("file changed", name))
        listed.add(name)
    print("Manifest OK", len(listed))


def digest(t, x, r):
    h = hashlib.sha256()
    for v, d in zip((t, x, r), ("<i8", "<f8", "<f8"), strict=True):
        h.update(np.ascontiguousarray(v, dtype=d).tobytes())
    return h.hexdigest()


def block(label, table):
    return [x for x in read(ROOT / "tables" / (table + ".csv")) if x["label"] == label]


def align(x, r, y, s):
    return (
        np.max(np.linalg.norm(x - y, axis=-1), axis=1),
        (r.inv() * s).magnitude().reshape(-1, 65).max(axis=1),
    )


def confirm(label, pilot):
    folder = ROOT / "evidence" / label
    seq = [p for p in pilot if p["group"] + "-" + p["run"] == label]
    n = len(seq) - 1
    gate = json.loads((folder / "gate.json").read_text())
    partial = gate["status"] == "NO_VALID_OUTPUT"
    if partial:
        validate_stop(folder, seq, gate)
    else:
        require(gate["status"] == "PASS", "unexpected status")
        check(seq, label)
    seal = folder / ("stop_seal.json" if partial else "sealed.json")
    sealed = json.loads(seal.read_text())
    require(
        sha(seal) == gate["seal"]
        and gate["intervals"] == n
        and gate["nodes"] == n + 1
        and gate["session"] == seq[0]["session"],
        "seal",
    )
    choices = block(label, "choices")
    controls = block(label, "controls")
    scores = block(label, "scores")
    solver = block(label, "optimizer")
    replay = block(label, "delivery")
    require(
        len(scores) == 6 * (n + 1)
        and len(choices) == n + 1
        and len(controls) == n + 1 - int(partial)
        and len(solver) == len(replay) == n,
        "ledger",
    )
    if partial:
        require(
            controls[-1]["terminal"] == "False"
            and choices[-1]["method"] == "NO_VALID_OUTPUT",
            "stop",
        )
    else:
        require(
            controls[-1]["terminal"] == "True" and choices[-1]["method"] == "NA",
            "terminal",
        )
    with np.load(folder / "proposals.npz", allow_pickle=False) as a:
        z = dict(a)
    with np.load(folder / "native.npz", allow_pickle=False) as a:
        data = dict(a)
    require(
        z["x"].shape == (n + 1, 6, 64, 3) and data["out_x"].shape == (n, 64, 3),
        "coverage",
    )
    for i, row in enumerate(seq):
        t = int(row["t0_us"])
        ts = t + 100000 * np.arange(1, 65)
        np.testing.assert_array_equal(ts, z["t"][i])
        k = int(row["parent_idx"])
        edge = int(row["edge_idx"])
        six = scores[i * 6 : i * 6 + 6]
        require(
            max(
                range(6),
                key=lambda j: (float(six[j]["S"]), float(six[j]["Q"]), edge == j, -j),
            )
            == k,
            "rank",
        )
        require(
            (
                choices[i]["sha256"] == sealed[f"live/choice_{i:03d}.npz"]
                if not partial or i < n
                else sha(folder / f"fault_{i:03d}.npz")
                == sealed[f"live/fault_{i:03d}.npz"]
            )
            and choices[i]["sdk_sha256"] == sealed[f"trace/sdk_{t}.npz"],
            "evidence locator",
        )
        for j, m in enumerate(six):
            require(
                int(m["step"]) == i
                and int(m["k"]) == j
                and int(m["win"]) == int(j == k)
                and m["sdk_hash"] == digest(ts, z["x"][i, j], z["r"][i, j]),
                "SDK hash",
            )
            for fld in ("S", "Q", "F", "first_c", "first_r"):
                require(
                    (int(m[fld] == "True") if fld == "F" else float(m[fld]))
                    == z[fld][i, j],
                    (label, i, j, fld),
                )
        if i == n:
            if partial:
                with np.load(folder / f"fault_{i:03d}.npz") as fault:
                    for a, b in (
                        ("x", "xyz"),
                        ("r", "rot"),
                        ("control", "state"),
                        ("rig", "rig"),
                        ("route", "route"),
                        ("t", "times"),
                    ):
                        np.testing.assert_array_equal(z[a][i], fault[b])
                    require(
                        int(fault["sent"]) == k
                        and six[k]["sdk_hash"] == row["p_hash"]
                        and six[k]["F"] == "False",
                        "failed parent",
                    )
            require(
                not any(v.endswith(f"mpc_{t}.npz") for v in sealed),
                "terminal MPC reference",
            )
            continue
        require(
            row["p_hash"] == six[k]["sdk_hash"]
            and float(row["p_s"]) == float(six[k]["S"])
            and float(row["p_q"]) == float(six[k]["Q"])
            and row["first_r"] == six[k]["first_r"],
            "P",
        )
        d = solver[i]
        if int(row["stomp_calls"]):
            msg = f"E01/v1/{row['run']}/{i}/0".encode()
            require(
                int(d["r27_seed"])
                == int.from_bytes(hashlib.sha256(msg).digest()[:8], "little")
                and int(d["selected"]) >= 0
                and float(d["near"]) in (1.25, 1.375, 1.5),
                "R2",
            )
        else:
            require(
                d["r27_seed"] == "NA"
                and float(d["near"]) == 1.25
                and all(float(d["c" + str(j)]) == 0 for j in range(8)),
                "bypass",
            )
        require(
            digest(ts, data["out_x"][i], data["out_r"][i]) == row["out_hash"], "OUT"
        )
        require(
            controls[i]["mpc_hash"] == sealed[f"native/controller/mpc_{t}.npz"]
            and replay[i]["request_wire"] == controls[i]["reference_hash"],
            "tap lookup",
        )
        require(
            all(replay[i][k] == "1" for k in ("request_exact", "exact_mpc", "out_mpc"))
            and int(replay[i]["planned_change"])
            == int(row["out_hash"] != row["p_hash"]),
            "dispatch reconstruction",
        )
        require(
            int(controls[i]["send_ns"])
            <= int(controls[i]["enter_ns"])
            < int(controls[i]["exit_ns"])
            <= int(controls[i]["done_ns"]),
            "order",
        )
        require(
            int(controls[i]["t0_us"]) == t
            and float(controls[i]["physics_to_next_m"]) < 0.001
            and float(controls[i]["physics_to_next_rad"]) < 0.001,
            "physics",
        )
    t = np.array([int(v["t0_us"]) for v in seq[:-1]])[:, None] + 100000 * np.arange(65)
    for key in ("t", "req_t", "mpc_t"):
        np.testing.assert_array_equal(t, data[key])
    np.testing.assert_array_equal(data["nxt"], z["rig"][1:])
    np.testing.assert_array_equal(data["rig"], z["rig"][:-1])
    x = np.concatenate((np.zeros((n, 1, 3)), data["out_x"]), axis=1)
    r = np.concatenate((np.tile(np.eye(3), (n, 1, 1, 1)), data["out_r"]), axis=1)
    a = Rotation.from_matrix(r.reshape(-1, 3, 3))
    b = Rotation.from_quat(data["req_q"].reshape(-1, 4))
    c = Rotation.from_quat(data["mpc_q"].reshape(-1, 4))
    y, h = data["req_x"], data["mpc_x"]
    gaps = np.max([align(x, a, y, b), align(x, a, h, c), align(y, b, h, c)], axis=0)
    require(np.max(gaps) < 0.001, "65 point mismatch")
    np.testing.assert_allclose(
        gaps,
        [[float(v[k]) for v in seq[:-1]] for k in ("max_pos_m", "max_rot_rad")],
        rtol=1e-5,
        atol=2e-9,
    )
    local = (
        Rotation.from_quat(data["rig"][:, 3:])
        .inv()
        .apply(data["nxt"][:, :3] - data["rig"][:, :3])
    )
    tracking = np.linalg.norm((local - x[:, 1])[:, :2], axis=1)
    np.testing.assert_allclose(
        tracking, [float(q["first_track_xy_m"]) for q in controls[:n]], atol=1e-7
    )
    if label.startswith("D-"):
        commits = block(label, "observations")
        require(
            len(commits) == n + 21 and len(block(label, "prefix_checks")) == 3,
            "D prefix",
        )
        for i, v in enumerate(commits, -20):
            require(
                int(v["step"]) == i
                and int(v["t_us"]) == t[0, 0] + i * 100000
                and (
                    i < 0
                    or (partial and i == n and int(v["t_us"]) == gate["stop"])
                    or int(v["written"]) < int(choices[i]["input_ns"])
                ),
                "D commit order",
            )
    print(
        label,
        n,
        "intervals",
        int(n * 65),
        "reference poses",
        gaps.max(axis=1).tolist(),
        "PREFIX VERIFIED / NO_VALID_OUTPUT" if partial else "PASS",
    )


def validate_stop(folder, seq, gate):
    err = json.loads((folder / "rejection.json").read_text())
    (scene,) = [
        v for v in read(ROOT / "protocol/scenes.csv") if v["run"] == gate["run"]
    ]
    require(
        len(seq) < int(scene["nodes"])
        and int(seq[-1]["t0_us"]) == gate["stop"]
        and gate["clock"]["last"] == int(scene["last"])
        and err["error"] == "Rejected: reverse segment"
        and err["status"] == "NO_VALID_OUTPUT"
        and err["step"] == len(seq) - 1
        and err["P"]["F"] == err["P"]["eligible"] == 0
        and err["P"]["v_min"] < -0.02
        and err["P"]["plan_hash"] == seq[-1]["p_hash"],
        "rejection evidence",
    )
    for i, v in enumerate(seq):
        t = int(scene["first"]) + 100000 * i
        require(
            int(v["step"]) == i
            and int(v["t0_us"]) == int(v["input_end_us"]) == t
            and int(v["future_end_us"]) == t + 6400000 <= int(scene["source_last"])
            and v["asset_sha"] == scene["asset_sha"]
            and v["actual_seed"] == scene["actual_seed"]
            and v["session"] == gate["session"]
            and v["terminal"] == "0"
            and int(v["issued"]) == int(i + 1 < len(seq))
            and v["st_calls"] == "1",
            "prefix clock",
        )
        on = int(v["first_r"]) > 0 or float(v["t0_gap_m"]) <= 0 or not int(v["road_ok"])
        require(
            int(v["stomp_calls"]) == int(on) and v["branch"] == ("T" if on else "ZT"),
            "prefix gate",
        )
        if i + 1 == len(seq):
            require(
                not on
                and v["p_ok"] == "0"
                and v["option_method"] == "NONE"
                and v["out_method"] == "NO_VALID_OUTPUT"
                and v["out_hash"] == v["next_t_us"] == "NA"
                and v["n_request"] == v["n_mpc"] == "0",
                "stop action",
            )
            continue
        option = v["option_method"]
        keep = v["p_ok"] == "1" and (
            option == "NONE"
            or (float(v["p_s"]), float(v["p_q"]))
            >= (float(v["option_s"]), float(v["option_q"]))
        )
        require(
            (keep or option in ("SEARCH", "G" if on else "Z0"))
            and v["out_method"] == ("P" if keep else option)
            and v["out_F"] == "1"
            and v["out_hash"] == (v["p_hash"] if keep else v["option_hash"])
            and 0 <= float(v["max_pos_m"]) < 0.001
            and 0 <= float(v["max_rot_rad"]) < 0.001
            and float(v["optimizer_ms"]) >= 0
            and int(v["next_t_us"]) == t + 100000
            and int(v["ref_first_us"]) == t
            and int(v["ref_last_us"]) == t + 6400000
            and v["n_mpc"] == v["n_request"] == "65",
            "prefix acceptance",
        )


def inventory(sessions):
    records = {}
    for row in read(ROOT / "tables/raw_index.csv"):
        path = Path(row["path"])
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and path.parts[:3] == ("runs", row["label"], row["attempt"]),
            "unsafe locator",
        )
        files = records.setdefault((row["label"], row["session"]), {})
        rel = Path(*path.parts[3:]).as_posix()
        require(rel not in files, "duplicate index")
        files[rel] = row["sha256"]
    for row in sessions:
        label = row["label"]
        root = ROOT / "evidence" / label
        files = records[label, row["session"]]
        complete = row["status"] == "PASS"
        path = root / ("sealed.json" if complete else "stop_seal.json")
        items = json.loads(path.read_text())
        require(
            sha(path) == row["seal"] and all(files[k] == v for k, v in items.items()),
            "index differs from seal",
        )
        if complete:
            require(
                files["sealed.json"] == row["seal"]
                and files["finished.json"] == sha(root / "finished.json"),
                "finished session",
            )
        for key, value in items.items():
            if key.startswith(("overlay/", "extension/")):
                require(
                    sha(ROOT / "code" / "active" / row["group"] / key) == value,
                    "execution source mismatch",
                )
            elif key in (
                "request.json",
                "live/start.json",
                "live/complete.json",
                "trace/evidence.json",
                "setup/verified.json",
                "setup/containers.json",
                "recovery/support.json",
                "recovery/runtime_exit.json",
            ):
                require(sha(root / Path(key).name) == value, "metadata mismatch")
        times = block(label, "events")
        require(
            len(times) == int(row["nodes"])
            and all(
                int(x["step"]) == i
                and int(x["ts"]) == int(times[0]["ts"]) + i * 100000
                and x["coverage"] == ("COMMON" if complete else "PREFIX_ONLY")
                for i, x in enumerate(times)
            ),
            "event coverage",
        )
        if not complete:
            continue
        (out,) = block(label, "outcomes")
        for key in ("collision_any", "fault", "offroad", "left_corridor_laterally"):
            active = [x for x in times if float(x[key]) > 0]
            require(
                int(out[key]) == int(bool(active))
                and int(float(out[key + "_frames"])) == len(active),
                "event count",
            )
        require(
            times[-1]["ts"] == out["evaluation_end_us"]
            and [x["ts"] for x in times if x["in_score"] == "1"]
            == [x["ts"] for x in times if int(x["ts"]) <= int(out["score_end_us"])],
            "score support",
        )
    if (ROOT / "tables/technical.csv").exists():
        for x in read(ROOT / "tables/technical.csv"):
            label = x["label"]
            root = ROOT / "attempts" / label / x["attempt"]
            seal = root / "stop_seal.json"
            files = records[label, x["session"]]
            require(
                sha(seal) == x["seal"] and files == json.loads(seal.read_text()),
                "technical seal",
            )
            require(
                x["session"] not in {v["session"] for v in sessions},
                "technical attempt scored",
            )
            n = int(x["published"])
            pilot = read(root / "pilot.csv")
            c = read(root / "controls.csv")
            delivery = read(root / "delivery.csv")
            sdk = np.load(root / "sdk.npz", allow_pickle=False)
            data = np.load(root / "native.npz", allow_pickle=False)
            scores = read(root / "scores.csv")
            require(
                len(pilot) == len(c) == len(delivery) == n == len(sdk["xyz"]) - 1
                and len(scores) == 6 * n,
                "technical ledger",
            )
            require(
                int(sdk["t0"][-1]) == int(x["t0_us"])
                and f"native/controller/mpc_{x['t0_us']}.npz" not in files,
                "action on unknown",
            )
            for i, row in enumerate(pilot):
                t = int(row["t0_us"])
                ticks = t + 100000 * np.arange(1, 65)
                require(
                    int(sdk["t0"][i]) == t
                    and int(sdk["t0"][i + 1]) == t + 100000
                    and c[i]["mpc_hash"] == files[f"native/controller/mpc_{t}.npz"]
                    and row["out_hash"]
                    == digest(ticks, data["out_x"][i], data["out_r"][i])
                    and all(
                        scores[6 * i + k]["sdk_hash"]
                        == digest(ticks, sdk["xyz"][i, k], sdk["rot"][i, k])
                        for k in range(6)
                    )
                    and delivery[i]["exact_mpc"] == delivery[i]["request_exact"] == "1",
                    "technical OUT",
                )
            for field in ("t", "req_t", "mpc_t"):
                np.testing.assert_array_equal(
                    data[field], sdk["t0"][:-1, None] + 100000 * np.arange(65)
                )
            xyz = np.concatenate((np.zeros((n, 1, 3)), data["out_x"]), axis=1)
            mat = np.concatenate(
                (np.tile(np.eye(3), (n, 1, 1, 1)), data["out_r"]), axis=1
            )
            rot = Rotation.from_matrix(mat.reshape(-1, 3, 3))
            for name in ("req", "mpc"):
                ref = Rotation.from_quat(data[name + "_q"].reshape(-1, 4))
                require(
                    np.max(align(xyz, rot, data[name + "_x"], ref)) < 0.001,
                    "technical reference",
                )
            masks = read(root / "unscored.csv")
            require(
                len(masks) == 384
                and sum(v["rm"] == "6" for v in masks) == int(x["unknown_road"]) > 0
                and all(v["om"] == "0" for v in masks)
                and all(float(v["anchor_m"]) > 6 for v in masks if v["rm"] == "6"),
                "technical map",
            )
            print(
                label,
                n,
                "further technical-attempt intervals verified separately, no score",
            )
    print("Seals, deployed modules and state events verified", len(sessions))


def main():
    manifest()
    pilot = read(ROOT / "tables/pilot.csv")
    sessions = read(ROOT / "tables/sessions.csv")
    scenes = {v["run"]: v for v in read(ROOT / "protocol/scenes.csv")}
    require(
        len(sessions) == len({v["session"] for v in sessions}) == 10
        and {v["label"] for v in sessions}
        == {g + "-" + r for g in "ED" for r in scenes}
        and len(pilot) == sum(int(v["nodes"]) for v in sessions),
        "sessions",
    )
    require(
        not {v["session"] for v in sessions}.intersection(
            x["session"] for x in read(ROOT / "reference/ABC_outcomes.csv")
        ),
        "old session",
    )
    inventory(sessions)
    for row in sessions:
        confirm(row["label"], pilot)
        seq = [p for p in pilot if p["session"] == row["session"]]
        keyed = [x for x in seq if x["issued"] == "1"]
        require(
            int(row["intervals"]) == len(keyed)
            and int(row["nodes"]) == len(seq)
            and int(row["stomp"]) == sum(int(v["stomp_calls"]) for v in keyed)
            and int(row["changed"]) == sum(v["p_hash"] != v["out_hash"] for v in keyed),
            "session totals",
        )
    outcomes = read(ROOT / "tables/outcomes.csv")
    valid = {x["session"]: x["label"] for x in sessions if x["status"] == "PASS"}
    require(
        len(outcomes) == len(valid)
        and valid == {x["session"]: x["label"] for x in outcomes},
        "outcome support",
    )
    if len(valid) == 10:
        result = pairs(pilot, outcomes)
    else:
        print("FULL TEN-SESSION CHECK NOT PASSED. Completed sessions:", len(valid))
        result = []
        old = {x["label"]: x for x in read(ROOT / "reference/ABC_outcomes.csv")}
        for cur in outcomes:
            g, r = cur["label"].split("-")
            b = {"E": "C", "D": "B"}[g]
            base = old[b + "-" + r]
            for q in (cur, base):
                require(
                    q["evaluation_end_us"] == scenes[r]["last"]
                    and q["first_decision_us"] == scenes[r]["first"]
                    and 0 <= float(q["U_common"]) <= 1,
                    "invalid completed window",
                )
            for name in METRICS:
                left, right = base[name], cur[name]
                d = (
                    "NA"
                    if left in ("NA", "") or right in ("NA", "")
                    else float(right) - float(left)
                )
                result.append(
                    dict(
                        optimized=g,
                        base=b,
                        run=r,
                        metric=name,
                        base_value=left,
                        new_value=right,
                        delta=d,
                    )
                )
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=result[0].keys())
    out.writeheader()
    out.writerows(result)
    require(
        list(csv.DictReader(io.StringIO(f.getvalue())))
        == read(ROOT / "tables/paired.csv"),
        "deltas",
    )
    print(
        "PACKAGE EVIDENCE VERIFIED",
        len(result),
        "paired metrics. ASL and complete optimization replay require the local archive.",
    )


if __name__ == "__main__":
    main()
