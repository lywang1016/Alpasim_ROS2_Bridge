import numpy as np
from ..path_cost import Rejected
from ..stomp_e01.parent import fit

def rebuild(xyz, rot):
    poses = np.c_[xyz[:, :2], np.arctan2(rot[:, 1, 0], rot[:, 0, 0])]
    try:
        return fit(poses, curve=True), ""
    except Rejected as e:
        if str(e) != "irregular parent tangent":
            raise
        return fit(poses, curve=True, coalesce=True), str(e)
