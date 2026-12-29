"""R2.7 adapter. Inputs are the selected geometry, static map, current static boxes and seed."""
from __future__ import annotations
import numpy as np


class RawReferenceSelected(RuntimeError):
    """No spline coefficients exist for the original wire fallback."""


class R27:
    def __init__(self, run, step, static_poses, static_sizes):
        self.run, self.step = run, int(step)
        self.poses = np.array(static_poses, dtype=float, copy=True)
        self.sizes = np.array(static_sizes, dtype=float, copy=True)
        if (self.poses.shape != (len(self.poses),7) or self.sizes.shape != (len(self.poses),3)
                or not np.isfinite(self.poses).all() or not np.isfinite(self.sizes).all()
                or not (self.sizes>0).all()):
            raise ValueError("need verified world-frame static boxes")
        self.calls = 0
        self.result = None
        self.fit_fix = None

    def __call__(self, feed, static):
        from step_E.stomp_e01.layers import Scene
        from step_E.stomp_e01.search import seed_for
        from step_E.stomp_r2.seed_v2 import geometry_seed
        from step_E.stomp_r2.solve import Config, optimize
        if self.calls:
            raise ValueError("R2.7 callback reused")
        self.calls += 1
        mp,dims,off=static
        k=feed["sent"]
        x=np.asarray(feed["xyz"][k],dtype=float)
        r=np.asarray(feed["rot"][k],dtype=float)
        rig=np.asarray(feed["rig"],dtype=float)
        fit,self.fit_fix,x,r = geometry_seed(x,r,feed.get("repair_seed", False))
        u,i=np.unique(fit[0].at,return_index=True)
        env=Scene(mp,rig,dims,off,self.poses,self.sizes,
                  parent_u=u,rear_z=np.r_[0.,x[:,2]][i])
        cfg=Config()
        if cfg.id!="e0c144182eed3e95":
            raise ValueError("unexpected R2.7 parameters")
        seed=seed_for(self.run,self.step,0)
        self.result,_,_,_=optimize(fit,dict(xyz=x,rot=r),env,seed,cfg)
        idx=self.result["selected"]
        if idx < 0:
            raise RawReferenceSelected("R2.7 selected the unmodified SDK geometry. No valid G spline.")
        selected=self.result["all_trials"][idx]
        return np.asarray(selected["c"],dtype=float),float(selected["near"])
