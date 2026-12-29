"""Fit a rear-axle curve and keep the correspondence to all original points."""
from dataclasses import dataclass
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid
import numpy as np
from ..path_cost.spatial import deform, require, DU_MAX, K_MAX


@dataclass(frozen=True)
class Parent:
    u: np.ndarray
    xy: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    at: np.ndarray
    xy_error: float
    yaw_error: float
    merged: int

    def trial(self, controls):
        return deform(self.u,self.xy,self.heading,self.curvature,controls)

    def at_original(self,p):
        """Diagnostic correspondence only. Not an executable timed trajectory."""
        return np.column_stack([np.interp(self.at,p.u,q)
                                for q in (p.rear[:,0],p.rear[:,1],np.unwrap(p.yaw))])


def fit(poses, spacing=DU_MAX, *, curve=False, coalesce=False):
    """poses are future-only local rear [x,y,yaw]. Start is exactly (0,0,0)."""
    p=np.asarray(poses,dtype=float)
    require(p.ndim==2 and p.shape[1]==3 and len(p)>=2 and np.isfinite(p).all(),'bad poses')
    require(.01<=spacing<=DU_MAX,'invalid spatial step')
    p=np.vstack([[0.,0.,0.],p])
    xy=p[:,:2]
    angle=np.unwrap(p[:,2])
    diff=np.diff(xy,axis=0)
    h=.5*(angle[1:]+angle[:-1])
    forward=np.sum(diff*np.column_stack((np.cos(h),np.sin(h))),axis=1)
    require(forward >= -.002-1e-9,'reverse segment')
    ds=np.linalg.norm(diff,axis=1)
    require((ds>=.002)|(abs(np.diff(angle))<.003),'rotation at standstill')
    t=np.r_[0.,np.cumsum(ds)]
    keep=[0]
    for i in range(1,len(p)):
        # Give the fixed initial tangent a 0.5 m support. Audit every skipped point.
        if t[i]-t[keep[-1]] >= (.50 if len(keep)==1 else .02):
            keep.append(i)
    if len(keep)>1 and keep[-1]!=len(p)-1: keep[-1]=len(p)-1
    require(len(keep)>=3 and t[-1]>=.5,'insufficient forward geometry')
    if coalesce:
        # Preserve endpoint and correspondence, remove excess chord length within
        # a stationary cluster before estimating derivatives.
        spans=np.linalg.norm(np.diff(xy[keep],axis=0),axis=1)
        require(spans>1e-7,'collapsed stationary cluster')
        t=np.interp(t,t[keep],np.r_[0.,np.cumsum(spans)])
    # Interpolate in chord length with a fixed start tangent. Avoid forcing a
    # noisy final SDK heading over a near-zero terminal interval.
    spline=CubicSpline(t[keep],xy[keep],bc_type=((1,[1.,0.]),'natural'),axis=0)
    dense=np.unique(np.r_[np.linspace(0,t[-1],max(101,int(np.ceil(t[-1]/.025))+1)),t])
    norm=np.linalg.norm(spline(dense,1),axis=1)
    require((norm>.8)&(norm<1.2),'irregular parent tangent')
    arc=cumulative_trapezoid(norm,dense,initial=0.)
    u=np.linspace(0,arc[-1],int(np.ceil(arc[-1]/spacing))+1)
    at=np.interp(t,dense,arc)
    tt=np.interp(u,arc,dense)
    d,dd=spline(tt,1),spline(tt,2)
    yaw=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    curv=(d[:,0]*dd[:,1]-d[:,1]*dd[:,0])/np.linalg.norm(d,axis=1)**3
    a,b=spline(dense,1),spline(dense,2)
    require(np.max(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/norm**3)<=K_MAX+1e-10,
            'parent over curvature')
    coords=spline(tt)
    estimate=np.column_stack([np.interp(at,u,x) for x in coords.T])
    xyerr=float(np.linalg.norm(estimate-xy,axis=1).max())
    yawerr=float(abs(np.angle(np.exp(1j*(np.interp(at,u,yaw)-angle)))).max())
    require(xyerr<=.02 and yawerr<=.04,'parent reconstruction residual')
    parent=Parent(u,coords,yaw,curv,at,xyerr,yawerr,len(t)-len(keep))
    return (parent,spline,arc,dense) if curve else parent
