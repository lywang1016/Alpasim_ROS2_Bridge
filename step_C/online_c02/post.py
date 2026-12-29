"""CPU-only, after the readback gate. No change to the session."""

import sys

from .contacts import measure
from .counterfactual import run as fork
from .datasets import readback
from .evaluate import evaluate
from .geometry import run as geometry

if __name__ == "__main__":
    for label in sys.argv[1:]:
        if not label.startswith("A-"):
            fork(label)
        evaluate(label)
        geometry(label)
        readback(label)
        measure(label)
