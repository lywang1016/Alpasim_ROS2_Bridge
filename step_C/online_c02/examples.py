"""Small, physically comparable proofs for the first discrepancy of each live session."""

from scipy.spatial.transform import Rotation

from .datasets import X
from .local import O, P, load, read, rows, save, sha, write
from .validate import job_for, lines


def example(label):
    g = read(P / "reviews" / label / "gate.json")
    i = g["first_switch"]
    if i is None:
        return
    job = job_for(label)
    f = lines(job / "live/choices.jsonl")[i]
    d = load(job / "live" / f"choice_{i:03d}.npz")
    t = f["t0_us"]
    actual = f["sent"]
    m = load(job / "native/controller" / f"mpc_{t}.npz")
    yaw = Rotation.from_matrix(d["sdk_rot"].reshape(-1, 3, 3)).as_euler("ZYX")[:, 0].reshape(6, 64)
    mpc_yaw = Rotation.from_quat(m["quat"][1:]).as_euler("ZYX")[:, 0]
    dest = O / "examples" / label
    dest.mkdir(parents=True, exist_ok=True)
    rows64 = []
    for k in range(6):
        for j in range(64):
            q = dict(
                k=k,
                tick=j + 1,
                us=int(m["us"][j + 1]),
                x=d["sdk_xyz"][k, j, 0],
                y=d["sdk_xyz"][k, j, 1],
                z=d["sdk_xyz"][k, j, 2],
                yaw=yaw[k, j],
                edge=int(k == f["edge"]),
                winner=int(k == f["winner"]),
                sent=int(k == actual),
            )
            q.update(
                {
                    key: d[key][k, j]
                    for key in (
                        "obs",
                        "road",
                        "om",
                        "rm",
                        "obs_cap",
                        "road_cap",
                        "obs_id",
                        "road_id",
                        "box_o",
                        "box_r",
                    )
                }
            )
            if k == actual:
                q.update(
                    mpc_x=m["xyz"][j + 1, 0],
                    mpc_y=m["xyz"][j + 1, 1],
                    mpc_z=m["xyz"][j + 1, 2],
                    mpc_yaw=mpc_yaw[j],
                )
            rows64.append(q)
    write(dest / "plan.csv", rows64)
    save(
        dest / "evidence.json",
        dict(
            frozen=f,
            counterfactual=read(X / "fork" / label / "difference.json"),
            mpc_sha256=sha(job / "native/controller" / f"mpc_{t}.npz"),
            state_at_compute=m["state"],
            enter_ns=m["enter"].item(),
            exit_ns=m["exit"].item(),
            status=m["status"].item(),
            control=rows(P / "reviews" / label / "controls.csv")[i],
        ),
    )
    print(label, i, f["edge"], f["winner"], actual)


if __name__ == "__main__":
    import sys

    for label in sys.argv[1:]:
        example(label)
