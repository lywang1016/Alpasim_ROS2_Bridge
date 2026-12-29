"""Only the post-selection processes import historical evidence."""

from common import *


def verify_lock():
    lock = get(OUT / "lock.json")
    for k, s in lock["files"].items():
        check(sha(OUT / k) == s, k + " changed")
    check(sha(ROOT / "compute.py") == lock["sequence"], "compute source changed")
    return lock


if __name__ == "__main__":
    print(verify_lock())
