"""Run consecutive sessions. No launch after a failed technical gate."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

LABELS = ("shadow-S2", "B-S2", "B-S4", "B-S5", "B-S1c", "B-S3")
ROOT = Path(os.environ["P"])
WORK = Path(os.environ["T"])


def main(labels):
    first = LABELS.index(labels[0])
    if tuple(labels) != LABELS[first : first + len(labels)]:
        raise ValueError("expected consecutive labels")
    for label in labels:
        for stage in ("launch", "validate"):
            name = f"{label}-{stage}-{time.time_ns()}"
            print(time.strftime("%F %T"), name, flush=True)
            with (WORK / (name + ".log")).open("x") as f:
                subprocess.run(
                    [
                        "/usr/bin/time",
                        "-v",
                        "-o",
                        str(WORK / (name + ".time")),
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "step_B.online_b02." + stage,
                        label,
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        proof = json.loads((ROOT / "reviews" / label / "gate.json").read_text())
        if proof["status"] != "PASS" or proof["label"] != label:
            raise RuntimeError(proof)
        print(
            label,
            proof["nodes"],
            "nodes",
            proof["issued"],
            "switches",
            proof["max_ref_m"],
            "reference m",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
