"""Compare pre-intervention evidence at the first policy call. Export no images."""

from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image

from .local import O, a_job, layout, messages, require, rows, write
from .validate import job_for


def camera_frames(job, t):
    with np.load(job / "trace" / f"sdk_{t}.npz", allow_pickle=False) as sdk:
        order = list(zip(sdk["camera_ids"].tolist(), sdk["image_us"].tolist(), strict=True))
    result = {}
    for m in messages(layout(job / "native")["asl"]):
        k = m.WhichOneof("log_entry")
        if k == "driver_request":
            break
        if k != "driver_camera_image":
            continue
        c = m.driver_camera_image.camera_image
        key = c.logical_id, c.frame_end_us
        if key in order:
            require(key not in result, "duplicate exposure")
            result[key] = (c.frame_start_us, c.image_bytes)
    require(set(order) == result.keys(), "missing first SDK camera frame")
    return order, result


def run():
    out = []
    for x in rows(O / "matching.csv"):
        right = x["pair"].split("__")[1]
        t = int(x["first_us"])
        a, b = camera_frames(a_job(x["run"]), t)
        c, d = camera_frames(a_job("R1") if right == "A-R1" else job_for(right), t)
        require(a == c, "camera order or acquisition clock")
        changed = total = 0
        for idx, key in enumerate(a):
            start, u = b[key]
            start2, v = d[key]
            require(start == start2, "exposure")
            one = Image.open(BytesIO(u))
            two = Image.open(BytesIO(v))
            require(one.size == two.size and one.mode == two.mode, "camera shape")
            pixels = one.width * one.height
            total += pixels
            count = 0
            max_error = 0
            mae = 0.0
            if u != v:
                diff = np.abs(np.asarray(one, dtype=np.int16) - np.asarray(two, dtype=np.int16))
                count = int(np.count_nonzero(np.any(diff != 0, axis=2)))
                max_error = int(diff.max())
                mae = float(diff.mean())
                changed += count
            out.append(
                dict(
                    pair=x["pair"],
                    slot=idx,
                    camera=key[0],
                    start_us=start,
                    end_us=key[1],
                    width=one.width,
                    height=one.height,
                    A_jpeg=sha256(u).hexdigest(),
                    other_jpeg=sha256(v).hexdigest(),
                    changed_pixels=count,
                    pixels=pixels,
                    max_abs_u8=max_error,
                    mean_abs_u8=mae,
                )
            )
        print(x["pair"], len(a), changed, total, flush=True)
    write(O / "camera_check.csv", out)


if __name__ == "__main__":
    run()
