"""Negative and positive control on the old portable native references, without score reinterpretation."""

from pathlib import Path
import numpy as np
import os
from verify import reference_geometry, rows, evaluate, Initial, sdk_to_rig
from step_D.online_de05.protocol import ORDER

for label in ORDER:
    d = Path(os.environ["AR"]) / "closed_loop" / label
    with np.load(d / "native.npz") as native, np.load(d / "proposals.npz") as data:
        z = dict(native)
        proposals = dict(data)
    reference_geometry(z)
    for i, row in enumerate(rows(d / "pilot.csv")):
        init = Initial(*proposals["control"][i])
        f = evaluate(sdk_to_rig(proposals["x"][i], proposals["r"][i]), init).feasible
        np.testing.assert_array_equal(f, proposals["F"][i])
        if row["issued"] == "1":
            rot = z["out_r"][i]
            pose = np.column_stack(
                [z["out_x"][i, :, :2], np.arctan2(rot[:, 1, 0], rot[:, 0, 0])]
            )
            assert int(evaluate(pose[None], init).feasible[0]) == int(row["out_F"])
    for field in ("req_x", "mpc_q"):
        changed = z[field].copy()
        changed[1, 62, 1] += 0.005
        try:
            reference_geometry(z | {field: changed})
        except ValueError:
            continue
        raise AssertionError(field)
    print(label, "65/65 geometry, F and injection rejection PASS", len(z["t"]))
