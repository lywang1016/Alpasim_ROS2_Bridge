"""Verify the archived copy byte for byte and write a portable inventory."""

import csv
import hashlib
import sys
from pathlib import Path


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    src, dest, manifest = map(Path, sys.argv[1:])
    count = size = 0
    with manifest.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256", "relative"])
        for p in sorted(src.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src)
                q = dest / rel
                tag = digest(p)
                if digest(q) != tag:
                    raise ValueError(q)
                sz = q.stat().st_size
                w.writerow([q, sz, tag, rel])
                count += 1
                size += sz
    print("Verified", count, "files", size, "bytes")
