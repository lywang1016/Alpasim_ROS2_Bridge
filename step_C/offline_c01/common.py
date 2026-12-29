"""C01 paths, conventions and portable table formats."""

import csv, gzip, hashlib, json, os
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ["O"])
CACHE = Path(os.environ["X"])
BATCH = Path(os.environ["W"])
HAND = Path(os.environ["K"])
ASSETS = Path(os.environ["U"])
RUNS = ["S1c", "S2", "S3", "S4", "S5", "R1"]
KEY = ["run", "step", "t0_us"]
IDX = KEY + ["idx"]
RES = 0.25
LOW = np.array([-80.0, -80.0])
HIGH = np.array([240.0, 80.0])
MARGIN = 0.5
CHANNELS = ["motor", "pedestrian", "rider", "static_obstacle", "other"]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return Path(p).read_text().strip()


def get(p):
    return json.loads(read(p))


def put(p, data):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    Path(p).write_text(
        json.dumps(data, default=convert, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def rows(p):
    with (gzip.open if str(p).endswith(".gz") else open)(p, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(p, lines, fields=None):
    if fields is None:
        lines = list(lines)
        fields = list(dict.fromkeys(k for r in lines for k in r))
    with (gzip.open if str(p).endswith(".gz") else open)(p, "wt", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", restval="NA")
        w.writeheader()
        for z in lines:
            w.writerow(
                {
                    k: "NA"
                    if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v)
                    else v
                    for k, v in z.items()
                }
            )


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def index():
    return list(rows(HAND / "Trajectory_Score_v1/a01r_index.csv"))


def keys(run, i, us):
    return dict(run=run, step=i, t0_us=int(us))


def first(a):
    return np.where(a.any(-1), a.argmax(-1) + 1, 0)


def words(vals):
    return "|".join(str(v) for v in vals) or "-"


def ids(b):
    return words(np.flatnonzero(b))


def xy_corners(center, yaw, dims):
    size = np.asarray(dims)[..., :2] * 0.5
    w = size[..., None, :] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    c = np.cos(yaw)[..., None]
    s = np.sin(yaw)[..., None]
    return center[..., None, :2] + np.stack(
        [c * w[..., 0] - s * w[..., 1], s * w[..., 0] + c * w[..., 1]], -1
    )


def rate(a, n):
    return float(a) / n if n else None


def channel(label):
    if label in ("automobile", "bus", "heavy_truck", "trailer", "truck", "motorcycle"):
        return 0
    if label == "person":
        return 1
    if label in ("rider", "cyclist", "bicycle"):
        return 2
    if label in ("static_obstacle", "barrier", "traffic_cone", "bollard"):
        return 3
    return 4
