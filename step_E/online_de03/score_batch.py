"""Run the official scorer on each sealed, independently verified rollout."""

from argparse import ArgumentParser
import subprocess
import sys
import time
from pathlib import Path
import os
from .batch import ORDER, ROOT
from step_C.online_c02.local import read, require


def process(watch):
    out = Path(os.environ["X"])
    for label in ORDER:
        done = out / "tables" / label / "done.json"
        gate = ROOT / "reviews" / label / "gate.json"
        while not gate.exists():
            if not watch:
                raise RuntimeError("no independent gate " + label)
            time.sleep(5)
        proof = read(gate)
        if proof["status"] != "PASS":
            print(label, "not scored", proof["status"], flush=True)
            continue
        if done.exists():
            require(read(done)["seal"] == proof["seal"], "stale score")
            continue
        print("SCORE", label, flush=True)
        with (out / (label + "-score-" + str(time.time_ns()) + ".log")).open(
            "x"
        ) as log:
            subprocess.run(
                [sys.executable, "-u", "-B", "-m", "step_E.online_de03.outcome", label],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print(label, read(done), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    process(parser.parse_args().watch)
