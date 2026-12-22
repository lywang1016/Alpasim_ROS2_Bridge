import csv
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if hasattr(x, "tolist"):
        return safe(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def readj(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def savej(p, x):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(safe(x), f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")


def table(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    require(fields, "CSV needs an explicit schema")
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(safe(rows))


def one(items, description):
    items = list(items)
    require(len(items) == 1, f"Expected exactly one {description}, found {len(items)}")
    return items[0]
