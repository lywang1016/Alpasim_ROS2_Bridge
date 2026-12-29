"""Signed clearance of the planning footprint, matching R2.7's erosion metric.

Accept already matched pairs in this BEV's frame. Only overlapping pairs
need a signed-depth computation. The mask and data source remain unchanged.
"""
import numpy as np


def signed_min(ego, other, rows, ids, pair_distance, unsigned):
    out = np.array(unsigned, dtype=float, copy=True)
    contact = np.asarray(pair_distance) <= 1e-10
    if not np.any(contact):
        return out
    rows = rows[contact]
    a, b = ego[rows], other[ids[contact]]
    if a.shape[1:] != (4, 2) or b.shape[1:] not in ((4, 2), (2, 2)):
        raise ValueError("need oriented rectangles or rail segments")

    def axes(z):
        x = z[:, 1] - z[:, 0]
        norm = np.linalg.norm(x, axis=-1)
        if not (norm > 0).all():
            raise ValueError("degenerate box/edge")
        x /= norm[:, None]
        y = np.column_stack((-x[:, 1], x[:, 0]))
        half_y = (np.linalg.norm(z[:, 3] - z[:, 0], axis=-1) * .5
                  if z.shape[1] == 4 else np.zeros(len(z)))
        return np.stack((x, y), 1), np.column_stack((.5 * norm, half_y))

    ea, ha = axes(a)
    eb, hb = axes(b)
    dirs = np.concatenate((ea, eb), 1)
    pa = np.abs(dirs @ ea.transpose(0, 2, 1))
    pb = np.abs(dirs @ eb.transpose(0, 2, 1))
    center = a.mean(1) - b.mean(1)
    slack = ((pa * ha[:, None]).sum(2) + (pb * hb[:, None]).sum(2)
             - np.abs((dirs * center[:, None]).sum(2)))
    depth = np.minimum(ha.min(1), (slack / pa.sum(2)).min(1))
    np.minimum.at(out, rows, -np.maximum(depth, 0.))
    return out
