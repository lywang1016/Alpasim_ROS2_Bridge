"""Independent mesh and actor diagnostics for the original, unmodified execution."""

import zipfile

import numpy as np
from a_pilot.common import readj, require, savej, table
from alpasim_utils.ply_io import load_mesh_vf
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shapely import LineString, get_parts


def mesh_support(mesh, probes):
    """Evaluate all projected triangles under each point, retaining multiple heights."""
    vertices, faces = mesh
    require(
        len(vertices)
        and len(faces)
        and np.isfinite(vertices).all()
        and faces.min() >= 0
        and faces.max() < len(vertices),
        "Bad ground mesh",
    )
    tri = vertices[faces]
    ab = tri[:, 1, :] - tri[:, 0, :]
    ac = tri[:, 2, :] - tri[:, 0, :]
    den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    nondegenerate = np.abs(den) > 1e-10
    lower, upper = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    center = (upper + lower) / 2
    near = nondegenerate & (np.linalg.norm(upper - lower, axis=1) < 6.0)
    small = np.flatnonzero(near)
    tree = cKDTree(center[small])
    large = np.flatnonzero(~near & nondegenerate)
    spans = np.full(len(probes), np.nan)
    errors = spans.copy()
    support_counts = np.zeros(len(probes), dtype=int)
    for i, p in enumerate(probes):
        big = large[((lower[large] <= p[:2] + 1e-8) & (upper[large] >= p[:2] - 1e-8)).all(axis=1)]
        idx = np.concatenate([small[tree.query_ball_point(p[:2], 3.000001)], big])
        d = p[:2] - tri[idx, 0, :2]
        u = (d[:, 0] * ac[idx, 1] - d[:, 1] * ac[idx, 0]) / den[idx]
        v = (ab[idx, 0] * d[:, 1] - ab[idx, 1] * d[:, 0]) / den[idx]
        inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
        heights = (tri[idx, 0, 2] + u * ab[idx, 2] + v * ac[idx, 2])[inside]
        if len(heights):
            spans[i] = np.ptp(heights)
            errors[i] = min(abs(heights - p[2]))
            support_counts[i] = len(heights)
    return errors, spans, support_counts, int((~nondegenerate).sum())


def ground(job, review, out):
    src = readj(review / "sources.json")
    dims = np.array(readj(review / "run-native.json")["ego_dims"])
    with zipfile.ZipFile(src["asset"]["path"]) as z:
        if "mesh_ground.ply" not in z.namelist():
            return {"status": "NO_MESH"}
        mesh = load_mesh_vf(z.read("mesh_ground.ply"))
    with np.load(review / "aligned.npz", allow_pickle=False) as data:
        local = np.array([[0, 0, -1], [-1, -1, -1], [-1, 1, -1], [1, -1, -1], [1, 1, -1]]) * dims / 2
        pos = data["box"]
        rot = Rotation.from_quat(data["box_q"]).as_matrix()
        points = pos[:, None, :] + np.einsum("nij,bj->nbi", rot, local)
    errors, spans, counts, bad = mesh_support(mesh, points.reshape(-1, 3))
    err = errors.reshape(-1, 5)
    table(
        out / "ground-samples.csv",
        [
            {
                "frame": i,
                "center_z_abs_error_m": row[0],
                "valid_points": int(np.isfinite(row).sum()),
                "max_abs_error_m": float(row.max()),
                "max_z_span_m": float(spans[i * 5 : i * 5 + 5].max()),
            }
            for i, row in enumerate(err)
        ],
    )
    return {
        "status": "GROUND_ONLY",
        "vertices": len(mesh[0]),
        "triangles": len(mesh[1]),
        "degenerate_xy": bad,
        "frames": len(err),
        "probes": len(counts),
        "covered_points": int((counts > 0).sum()),
        "covered_centers": int(np.isfinite(err[:, 0]).sum()),
        "all_five": int(np.isfinite(err).all(axis=1).sum()),
        "multilayer_spread_over_1m": int((spans > 1.0).sum()),
        "center_abs_z_delta_median_m": float(np.nanmedian(err[:, 0])),
        "center_abs_z_delta_p95_m": float(np.nanpercentile(err[:, 0], 95)),
        "max_z_spread_m": float(np.nanmax(spans)),
        "semantic_drivability": None,
    }


def forward_screen(review, qc, out):
    """Approximate same-heading lead screen. No lane assignment or fault inference."""
    info = readj(review / "actor-index.json")
    with (
        np.load(qc / "visibility.npz", allow_pickle=False) as vis,
        np.load(review / "aligned.npz", allow_pickle=False) as data,
    ):
        states = vis["actor_states"][-len(data["t_us"]) :]
        present = vis["actor_mask"][-len(data["t_us"]) :]
        require(
            np.array_equal(vis["grid_us"][-len(data["t_us"]) :], data["t_us"]),
            "Scan clock",
        )
        ego = data["box"]
        q = Rotation.from_quat(data["box_q"]).as_matrix()
        objects = [
            i
            for i, a in enumerate(info)
            if not a["static"]
            and a["label"]
            in (
                "automobile",
                "heavy_truck",
                "bus",
                "truck",
                "motorcycle",
                "van",
                "trailer",
            )
        ]
        rows = []
        for i in range(len(ego)):
            found = []
            for j in objects:
                if not present[i, j]:
                    continue
                rel = q[i].T @ (states[i, j, :3] - ego[i])
                if not (0 < rel[0] <= 50 and abs(rel[1]) <= 1.8 and abs(rel[2]) <= 1.5):
                    continue
                heading = Rotation.from_quat(states[i, j, 3:]).as_matrix()[:, 0]
                if heading @ q[i, :, 0] < np.cos(np.deg2rad(30)):
                    continue
                speed = (
                    None
                    if not i or not present[i - 1, j]
                    else float(np.linalg.norm(states[i, j, :2] - states[i - 1, j, :2]) * 10)
                )
                found.append((float(rel[0]), j, speed))
            if found:
                dx, j, speed = min(found)
                rows.append(
                    {
                        "frame": i,
                        "actor_index": j,
                        "longitudinal_m": dx,
                        "backward_speed_mps": speed,
                    }
                )
    table(
        out / "forward.csv",
        rows,
        ["frame", "actor_index", "longitudinal_m", "backward_speed_mps"],
    )
    return {
        "frames": len(rows),
        "actors": len({r["actor_index"] for r in rows}),
        "nearest_forward_center_m": min((r["longitudinal_m"] for r in rows), default=None),
        "speed_observed": sum(r["backward_speed_mps"] is not None for r in rows),
    }


def raw_crossings(review, qc):
    """Count raw crossings before PET screening, independent of replay interpolator."""
    actors = readj(review / "actor-index.json")
    with (
        np.load(review / "aligned.npz", allow_pickle=False) as a,
        np.load(qc / "visibility.npz", allow_pickle=False) as v,
    ):
        t = a["t_us"]
        present = v["actor_mask"][-len(t) :]
        states = v["actor_states"][-len(t) :]
        ego = {
            "reference": LineString(a["gt"][:, :2]),
            "executed": LineString(a["box"][:, :2]),
        }
    tracks = []
    for j, item in enumerate(actors):
        if item["static"] is not False:
            continue
        slots = np.flatnonzero(present[:, j])
        for seg in np.split(slots, np.where(np.diff(slots) > 1)[0] + 1):
            if len(seg) > 1:
                tracks.append(LineString(states[seg, j, :2]))
    output = {"dynamic_track_segments": len(tracks)}
    for label, line in ego.items():
        angles = []
        points = 0
        for path in tracks:
            for p in get_parts(path.intersection(line)):
                if p.geom_type != "Point" or p.is_empty:
                    continue
                points += 1
                directions = []
                for geom in [path, line]:
                    pos = geom.project(p)
                    span = min(pos, geom.length - pos, 1.0)
                    if span < 0.1:
                        break
                    vec = np.subtract(
                        geom.interpolate(pos + span).coords[0],
                        geom.interpolate(pos - span).coords[0],
                    )
                    if np.linalg.norm(vec) < 0.1:
                        break
                    directions.append(vec / np.linalg.norm(vec))
                if len(directions) == 2:
                    cos = abs(directions[0] @ directions[1])
                    angles.append(float(np.degrees(np.arccos(min(cos, 1.0)))))
        output[label + "_raw_xy_crossings"] = points
        output[label + "_defined_angles"] = len(angles)
        output[label + "_max_acute_deg"] = max(angles, default=None)
    return output


def generate(job, output):
    output.mkdir()
    result = {
        "ground": ground(job.job, job.review, output),
        "forward": forward_screen(job.review, job.qc, output),
        "centers": raw_crossings(job.review, job.qc),
    }
    savej(output / "support.json", result)
    table(
        output / "geometry.csv",
        [
            dict(
                run_id=job.label,
                **result["ground"],
                **result["centers"],
                **{"forward_" + k: v for k, v in result["forward"].items()},
            )
        ],
    )
