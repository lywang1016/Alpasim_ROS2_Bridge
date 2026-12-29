"""Spatial stage only. SI units. Geometry and occupancy must be in the same frame.
The parent is an already validated, arc-length-sampled rear-axle curve including t0.
If Rejected is raised, record why. Do not send rejected trials to STOMP weighting.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import BSpline

M = 0.5                # S v1, applied to raw distances exactly once
K_MAX = 0.35           # tan(delta_max) / wheelbase from the current calibration
WHEELBASE = 2.85
D_MAX = 1.50           # provisional local search radius in metres
DU_MAX = 0.25          # equal steps in parent arc length
N_FREE = 8


class Rejected(ValueError):
    """Unusable data or an invalid spatial perturbation. Never a successful plan."""


def require(condition, message):
    if not np.all(condition):
        raise Rejected(message)


def array(value, shape, name):
    a = np.asarray(value, dtype=float)
    require(a.shape == shape and np.isfinite(a).all(), name)
    return a


@dataclass(frozen=True)
class Path:
    u: np.ndarray          # parent arc length
    rear: np.ndarray       # new rear axle coordinates
    yaw: np.ndarray        # new tangent direction
    kappa: np.ndarray      # new curvature
    s: np.ndarray          # NEW arc length to be passed to S-T
    offset: np.ndarray     # normal displacement


@dataclass(frozen=True)
class Layer:
    # One row for every spatial sample, including the anchor at index 0.
    # +inf is reserved for verified clear space. Unknown coverage requires False.
    grid_m: np.ndarray        # raw grid distance before inflation, nonnegative
    gap_m: np.ndarray         # continuous geometry gap, negative for local intrusion
    valid: np.ndarray         # boolean, all spatial/height/support checks
    suspect_outside: np.ndarray | None = None  # line-only road crossing ambiguity


def spline_knots(length, near=None):
    """Clamped cubic on 9 spans. A tuple specifies the first interior stations."""
    if near is None:
        return np.r_[np.zeros(3), np.linspace(0, length, 10), np.full(3, length)]
    if np.isscalar(near):
        require(near > 0, 'invalid first span')
        if length <= 9*near:
            return spline_knots(length)
        near = np.arange(1, 4) * near
    prefix = np.r_[0., near]
    require(2 <= len(prefix) <= 9 and prefix[-1] < length and np.all(np.diff(prefix)>0),
            'invalid knots')
    spans = np.r_[prefix[:-1], np.linspace(prefix[-1],length,11-len(prefix))]
    require(np.diff(spans)>1.e-7, 'collapsed spans')
    return np.r_[np.zeros(3),spans,np.full(3,length)]


def deform(u, rear0, yaw0, kappa0, controls, *, near=None):
    """Normal-offset clamped cubic spline. Parent fields must describe one C2 curve.
    No time-indexed samples are accepted in lieu of an equal-distance grid.
    """
    u = np.asarray(u, dtype=float)
    n = u.size
    require(u.ndim == 1 and n >= 3 and np.isfinite(u).all() and u[0] == 0, 'arc grid')
    du = np.diff(u)
    require(du.min() > 0 and du.max() <= DU_MAX + 1e-9 and
            np.allclose(du, du[0], rtol=1e-6, atol=1e-10), 'resample parent by arc length')
    rear0 = array(rear0, (n, 2), 'rear axle')
    yaw0 = array(yaw0, (n,), 'heading')
    k = array(kappa0, (n,), 'curvature')
    c = array(controls, (N_FREE,), '8 free offsets')
    require(np.max(np.abs(c)) <= D_MAX, 'lateral bound')
    # A local consistency guard. Fitting and validating the parent is upstream.
    chord = np.diff(rear0, axis=0)
    theta = np.unwrap(yaw0)
    mid = (theta[1:] + theta[:-1]) / 2
    tangent = np.stack((np.cos(mid), np.sin(mid)), axis=1)
    require(np.linalg.norm(chord / du[:, None] - tangent, axis=1) <= .03,
            'inconsistent parent arc length or heading')
    require(np.abs(np.diff(theta) - du*(k[1:]+k[:-1])/2) <= .01,
            'inconsistent parent curvature')
    coeff = np.r_[0., 0., 0., c, c[-1]]
    knots = spline_knots(u[-1], near)
    spline = BSpline(knots, coeff, 3, extrapolate=False)
    d, dp, ddp = (spline(u, nu=i) for i in range(3))
    normal = np.stack((-np.sin(yaw0), np.cos(yaw0)), axis=1)
    rear = rear0 + d[:, None] * normal
    a = 1. - k*d
    require(a > 0., 'normal coordinate reversal')
    da = -np.gradient(k, u, edge_order=2)*d - k*dp
    jac = np.hypot(a, dp)
    s = np.r_[0., np.cumsum(du*(jac[1:] + jac[:-1])/2)]
    yaw = yaw0 + np.arctan2(dp, a)
    curvature = (k + (a*ddp - dp*da)/jac**2) / jac
    require(np.abs(curvature) <= K_MAX + 1e-10, 'steering curvature bound')
    return Path(u, rear, yaw, curvature, s, d)


def footprints(path, length, width, centre_from_rear):
    """Full calibrated rectangle. Supply the signed 2-D body-centre offset in body axes."""
    require(np.isfinite([length, width]).all() and min(length, width) > 0., 'dimensions')
    centre = array(centre_from_rear, (2,), 'body offset')
    corners = centre + np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * [length/2, width/2]
    c, s = np.cos(path.yaw), np.sin(path.yaw)
    rot = np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)
    return path.rear[:, None, :] + np.einsum('nij,kj->nki', rot, corners)


def point_in_box_depth(local_xy, half_size):
    """Local intrusion proxy for supplied obstacle/edge samples in body-centre axes.
    This is not a signed distance to the exterior of the road. Segment coverage
    must be checked independently. Passing only segment endpoints can miss a hit.
    """
    pts = np.asarray(local_xy, dtype=float)
    half = array(half_size, (2,), 'half size')
    require(pts.ndim == 2 and pts.shape[1] == 2 and np.isfinite(pts).all()
            and (half > 0.).all(), 'point coordinates')
    return float(np.max(np.min(half - np.abs(pts), axis=1), initial=0.))


def margin_terms(gap):
    """Pointwise severity, independent of the 0.25 m grid and of any timing."""
    gap = np.asarray(gap, dtype=float)
    require(~np.isnan(gap) & ~np.isneginf(gap), 'unknown gap')
    return np.maximum(0., 1.-gap/M)**2


def _layer(x, n, saturation, *, road=False):
    valid = np.asarray(x.valid)
    require(valid.shape == (n,) and valid.dtype == np.bool_ and valid.all(),
            'unknown coverage')
    if x.suspect_outside is not None:
        flags = np.asarray(x.suspect_outside)
        require(flags.shape == (n,) and flags.dtype == np.bool_ and not flags.any(),
                'unresolved road side')
    grid = np.asarray(x.grid_m, dtype=float)
    gap = np.asarray(x.gap_m, dtype=float)
    require(grid.shape == gap.shape == (n,) and (grid >= 0.).all() and
            not np.isnan(gap).any() and not np.isneginf(gap).any(), 'raw distances')
    # The anchor is fixed. Only positive stations enter the cost.
    hit = int(np.any((gap if road else grid)[1:] <= M))
    e = margin_terms(gap[1:])
    xnorm = np.clip((gap[1:]-M)/(saturation-M), 0., 1.)
    return hit, float(.5*(np.max(e)+np.mean(e))), xnorm*(2.-xnorm)


def path_cost(path, static, road):
    """For one path generated by deform(). Unknown layers are never treated as empty.
    Return the scalar to minimize and its audit fields, not a replacement for S v1.
    """
    n = len(path.u)
    ho, eo, fo = _layer(static, n, 10.)
    hr, er, fr = _layer(road, n, 2., road=True)
    require(np.diff(path.s) > 0., 'invalid new arc length')
    require(np.abs(path.kappa) <= K_MAX + 1e-10, 'curvature')
    gap = float(np.mean(1. - np.minimum(fo, fr)))
    deviation = (path.offset[1:]/D_MAX)**2
    ref = float(.5*(np.mean(deviation)+deviation[-1]))
    bend = float(np.mean((path.kappa[1:]/K_MAX)**2))
    rate = float(np.mean((WHEELBASE*np.diff(path.kappa)/(K_MAX*np.diff(path.s)))**2))
    # Dimensionless, provisional weights only within a risk class.
    a = 8.*eo + 4.*er + gap + ref + .1*bend + .2*rate
    require(np.isfinite(a) and a >= 0., 'non-finite loss')
    tier = 2*ho+hr
    j = min(tier + a/(1.+a), float(np.nextafter(float(tier+1), -np.inf)))
    return dict(J=j, tier=tier, hit_static=ho, hit_road=hr, A=a,
                static=eo, road=er, clearance=gap, reference=ref,
                curvature=bend, curvature_change=rate)
