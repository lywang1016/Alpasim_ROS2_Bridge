"""Generate additional post-hoc diagnostics with no runtime dependency."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from .batch import ROOT, ORDER
from step_C.online_c02.local import read, require


def process(watch):
    out = Path(os.environ["X"])
    for label in ORDER:
        home = out / "tables" / label
        done = home / "done.json"
        gate = ROOT / "reviews" / label / "gate.json"
        while not done.exists():
            if gate.exists() and read(gate)["status"] != "PASS":
                break
            if not watch:
                raise RuntimeError("missing score " + label)
            time.sleep(5)
        else:
            checked = home / "checked.json"
            if not checked.exists():
                with (out / (label + "-detail-" + str(time.time_ns()) + ".log")).open(
                    "x"
                ) as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-B",
                            "-m",
                            "step_E.online_de03.diagnostics",
                            label,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            require(read(checked)["seal"] == read(gate)["seal"], "stale diagnostics")
            print("CHECKED", label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    process(parser.parse_args().watch)
