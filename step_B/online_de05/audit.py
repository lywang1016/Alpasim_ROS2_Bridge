"""Check source isolation and B/D look-ahead evidence on the host only."""

import hashlib
import json
import csv


def check_inputs(folder):
    start = json.loads((folder / "evidence/live/start.json").read_text())
    cfg = json.loads((folder / "evidence/setup/verified.json").read_text())
    label = folder.name
    recorded = label[0] in "CE"
    ext = cfg["extension"]
    if (
        ("step_C/online_c02/source.py" in ext) != recorded
        or start["mode"] != ("E" if recorded else "D")
        or start["group"] != label[0]
    ):
        raise ValueError("unexpected provider")
    with (folder / "pilot.csv").open(newline="") as stream:
        pilot = list(csv.DictReader(stream))
    for row in pilot:
        t = int(row["t0_us"])
        if int(row["input_end_us"]) != t + 6400000 * int(recorded):
            raise ValueError((label, t, "lookahead"))
        if label[0] in "BC" and int(row["issued"]):
            if row["branch"] != "PURE" or row["out_hash"] != row["p_hash"]:
                raise ValueError((label, t, "changed pure plan"))
    return dict(
        label=label,
        nodes=len(pilot),
        recorded=recorded,
        input_lead_us=int(recorded) * 6400000,
        source_mounted="step_C/online_c02/source.py" in ext,
        scoring=ext["scoring.py"],
        kernel=ext["e02.so"],
        serialized=hashlib.sha256(json.dumps(ext, sort_keys=True).encode()).hexdigest(),
    )
