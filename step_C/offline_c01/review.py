"""Post-lock context only. No path edits or reuse of native labels for scoring."""

from common import *
from guard import verify_lock


def review():
    verify_lock()
    vec = load(CACHE / "vectors.npz")
    layers = load(CACHE / "layers.npz")
    dec = list(rows(OUT / "replay/decisions.csv"))
    pairs = list(rows(OUT / "paired.csv"))
    lookup = {(v["run"], int(v["step"])): i for i, v in enumerate(dec)}
    summaries = []
    ticks = []
    for run in RUNS:
        d = load(CACHE / (run + ".npz"))
        for z in (x for x in pairs if x["run"] == run and x["primary"] == "1"):
            s = int(z["step"])
            i = lookup[run, s]
            a = int(z["edge"])
            b = int(z["winner"])
            key = keys(run, s, z["t0_us"])
            event = vec["vobj"][i] | vec["vroad"][i]
            flags = {
                tag: int(event[int(z[tag])].any())
                for tag in ["edge", "winner", "no_progress_winner", "no_actuator_winner"]
            }
            source = z["edge_target"]
            barriers = layers["road"][i] <= 0.5
            contact = layers["obs"][i] <= 0.5
            clear = ~event.any(-1)
            cc = ~(contact | barriers).any(-1)
            why = "S 首选" if z["priority"] == "S" else z["priority"] + " 破同分"
            if z["group"] == "opportunity":
                if cc.any():
                    why += "，存在双缓冲外候选"
                elif barriers[:, 0].all():
                    why += "，六条首帧都在路缘缓冲内"
                elif contact.any(-1).all():
                    why += "，六条均进入障碍缓冲"
                else:
                    why += "，规划层全触发"
            summaries.append(
                key
                | dict(
                    cluster=z["cluster"],
                    group=z["group"],
                    edge=a,
                    winner=b,
                    changed=int(a != b),
                    native_clear=ids(clear),
                    plan_clear=ids(cc),
                    edge_hit=flags["edge"],
                    winner_hit=flags["winner"],
                    without_progress=int(z["no_progress_winner"]),
                    without_progress_hit=flags["no_progress_winner"],
                    progress_ok=int(z["progress_ok"]),
                    previous_progress=int(z["old_progress"]),
                    selection=why,
                    positive_obs_grid_on_vector_contact=int(
                        ((layers["obs"][i] > 0) & vec["vobj"][i]).sum()
                    ),
                    positive_road_grid_on_vector_trigger=int(
                        ((layers["road"][i] > 0) & vec["vroad"][i]).sum()
                    ),
                    tip_warnings=int(layers["tip"][i].sum()),
                )
            )
            if z["group"] != "all_conflict":
                continue
            check(
                set(z["first_subjects"].split("|")) == {source} and source.startswith("O"),
                "review mixed targets",
            )
            obj = int(source[1:]) - 1
            origin = d["rig"][s, :3]
            rot = Rotation.from_quat(d["rig"][s, 3:]).as_matrix()
            positions = (d["actors"][s : s + 65, obj, :3] - origin) @ rot
            t = first(vec["vobj"][i])
            for idx, u in enumerate(t):
                k = int(u)
                check(1 <= k <= 64, "missing collision")
                p0, p1 = positions[k - 1], positions[k]
                c0 = d["offset"][:3] if k == 1 else d["centers"][s, idx, k - 2]
                c1 = d["centers"][s, idx, k - 1]

                def projected(gap):
                    yaw = d["poses"][s, idx, k - 1, 2]
                    return gap[:2] @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

                rel = projected(p1 - c1)
                velocity = projected((p1 - p0) - (c1 - c0)) / 0.1
                speed = np.linalg.norm((p1 - p0)[:2]) / 0.1
                check(np.isfinite([*rel, *velocity, speed]).all(), "incomplete near event")
                ticks.append(
                    key
                    | dict(
                        idx=idx,
                        orig=int(idx == a),
                        chosen=int(idx == b),
                        cluster=z["cluster"],
                        tick=k,
                        event_us=int(z["t0_us"]) + k * 100000,
                        target=source,
                        static=int(d["static"][obj]),
                        target_mps=speed,
                        target_x_m=rel[0],
                        target_y_m=rel[1],
                        relative_vx_mps=velocity[0],
                        relative_vy_mps=velocity[1],
                        first_tick_range=int(np.ptp(t)),
                    )
                )
    write(OUT / "case_review.csv", summaries)
    write(OUT / "contact_context.csv", ticks)


if __name__ == "__main__":
    review()
