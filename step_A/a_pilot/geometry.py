"""Execution-only diagnostics. No risk scores are sent to a planner."""
import numpy as np
from .common import require
from .metrics import episodes


def convex_ttc(a, b, relative_v, cap):
    """First overlap time of two translating convex polygons with fixed heading."""
    a,b=np.asarray(a,float)[:,:2],np.asarray(b,float)[:,:2]
    edges=np.concatenate([np.roll(u,-1,axis=0)-u for u in (a,b)])
    axis=np.stack([-edges[:,1],edges[:,0]],axis=1)
    axis=axis[np.linalg.norm(axis,axis=1)>1e-10]
    require(len(axis)>=4 and np.isfinite(relative_v).all(),"Invalid TTC geometry")
    axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    pa,pb=a@axis.T,b@axis.T
    lo=pa.min(0)-pb.max(0)
    hi=pa.max(0)-pb.min(0)
    rel=axis@np.asarray(relative_v)
    moving=np.abs(rel)>1e-9
    if np.any((~moving) & ((lo>1e-8)|(hi< -1e-8))):
        return np.inf
    if not moving.any():
        return 0.
    x=lo[moving]/rel[moving]
    y=hi[moving]/rel[moving]
    start=max(0., np.minimum(x,y).max())
    end=min(cap,np.maximum(x,y).min())
    return float(start) if start<=end+1e-9 else np.inf


def get_shape(x):
    for prop in ("polygon","polygon_2d","footprint","poly","shape","poly_2d",
                 "polygon_xy","geometry","base_polygon","base"):
        shape=getattr(x,prop,None)
        if hasattr(shape,"exterior"):
            return shape
    if hasattr(x,"exterior"):
        return x
    for shape in getattr(x,"__dict__",{}).values():
        if hasattr(shape,"exterior"):
            return shape
    return None


def center(p):
    return np.array([p.centroid.x,p.centroid.y])


def pet(a,b,t):
    """Intervals from sampled polygon occupancy. Censored intervals never get an artificial PET."""
    require(len(a)==len(b)==len(t) and len(t)>1 and np.all(np.diff(t)>0),"Bad PET clock")
    if any(v is None for v in [*a,*b]):
        return dict(status="coverage_gap",pet_s=None)
    def iv(z):
        w=np.r_[0,np.asarray(z,int),0]
        return list(zip(np.flatnonzero(np.diff(w)>0),np.flatnonzero(np.diff(w)<0)))
    ea,eb=iv(a),iv(b)
    if not ea or not eb:
        return dict(status="not_both_entered",pet_s=None)
    if len(ea)!=1 or len(eb)!=1:
        return dict(status="multiple_passages_review",pet_s=None)
    (a0,a1),(b0,b1)=ea[0],eb[0]
    if min(a0,b0)==0 or max(a1,b1)==len(t):
        return dict(status="censored",pet_s=None)
    common=dict(ego_enter_s=t[a0],ego_exit_s=t[a1],other_enter_s=t[b0],other_exit_s=t[b1])
    if max(a0,b0)<min(a1,b1):
        return dict(status="overlap",pet_s=None,**common)
    return dict(status="ego_first" if a1<=b0 else "other_first",
                pet_s=t[max(a0,b0)]-t[min(a1,b1)],**common)


def measure(sim, rows, actor_info, protocol, zones=(), *, snapshots=None):
    """Use the local scorer's 3D intersections. TTC and clearance are explicitly XY proxies."""
    info={str(x["id"]):x for x in actor_info}
    dt=np.diff([r["ts"] for r in rows])*1e-6
    cap=protocol["ttc_cap_s"]
    level=protocol["low_ttc_s"]
    require(0<level<=cap,"Invalid TTC cutoffs")
    prev={}
    active=set()
    events=[]
    trace=[]
    missing=set()
    mismatch=direction_mismatch=0
    zone_polys=[]
    if zones:
        from shapely.geometry import Polygon
        for z in zones:
            p=Polygon(z["polygon_local_xy"])
            require(p.is_valid and p.area>0,"Invalid manually verified zone")
            zone_polys.append((z,p,[],[]))
    for i,r in enumerate(rows):
        at=sim.actor_polygons.get_polygons_at_time(int(r["ts"]))
        ek=at.get_idx_for_agent("EGO")
        box=at.boxes[ek]
        polys={str(k):get_shape(at.boxes[j]) for j,k in enumerate(at.agent_ids)}
        ego=polys["EGO"]
        if any(v is None for v in polys.values()):
            missing.add(type(box).__name__)
        for z,p,occ_a,occ_b in zone_polys:
            for key,occ in [("EGO",occ_a),(str(z["other_id"]),occ_b)]:
                shape=polys.get(key)
                occ.append(None if shape is None else bool(shape.intersects(p)))
        centers={k:center(shape) for k,shape in polys.items() if shape is not None}
        vel={k:(c-prev[k])/dt[i-1] for k,c in centers.items() if i>0 and k in prev}
        hits=set()
        directions={}
        front=at.get_front_bumper_line_for_agent("EGO")
        rear=at.get_rear_bumper_line_for_agent("EGO")
        static_d=np.inf
        static_n=0
        mind=np.inf
        ttc=np.inf
        complete=True
        near=None
        soon=None
        for j,name in enumerate(at.agent_ids):
            k=str(name)
            if j==ek:
                continue
            obj=at.boxes[j]
            other=polys[k]
            touch=bool(box.intersects(obj))
            rv=vel[k]-vel["EGO"] if k in vel and "EGO" in vel else None
            if touch:
                hits.add(k)
                directions[k] = ("front" if obj.footprint.intersects(front) else
                                 "rear" if obj.footprint.intersects(rear) else "lateral")
                if k not in active:
                    u=prev.get(k)
                    direction=None if u is None or "EGO" not in prev else u-prev["EGO"]
                    vnorm=None
                    if rv is not None and direction is not None and np.linalg.norm(direction)>1e-6:
                        vnorm=-float(direction@rv/np.linalg.norm(direction))
                    meta=info.get(k,{})
                    events.append(dict(other_id=k,t_s=r["t_s"],label=meta.get("label"),
                           static=meta.get("static"),relative_mps=None if rv is None else np.linalg.norm(rv),
                           radial_closing_mps=vnorm,object_direction=directions[k],
                           ego_last_interval_mps=np.linalg.norm(vel["EGO"]) if "EGO" in vel else None,
                           other_last_interval_mps=np.linalg.norm(vel[k]) if k in vel else None,
                           frame_front=r["collision_front"],
                           frame_lateral=r["collision_lateral"],frame_rear=r["collision_rear"]))
            if ego is None or other is None:
                complete=False
                continue
            clearance=ego.distance(other)
            if info.get(k,{}).get("static") is True:
                static_n+=1
                static_d=min(static_d,clearance)
            if clearance<mind:
                mind,near=clearance,k
            if rv is None:
                complete=False
            elif clearance <= cap*np.linalg.norm(rv)+1e-7:
                a=np.asarray(ego.convex_hull.exterior.coords)
                b=np.asarray(other.convex_hull.exterior.coords)
                tau=convex_ttc(a,b,rv,cap)
                if tau<ttc:
                    ttc,soon=tau,k
        if snapshots is not None:
            snapshots.append((set(polys)-{"EGO"}, directions))
        mismatch+=int(bool(hits)!=bool(r["collision_any"]))
        official={k for k in ("front","lateral","rear") if r["collision_"+k]}
        direction_mismatch+=int(set(directions.values())!=official)
        trace.append(dict(t_s=r["t_s"],contact_directions="|".join(
                          f"{k}={v}" for k,v in sorted(directions.items())),nearest=near,clearance_xy_m=mind if np.isfinite(mind) and
                          all(p is not None for p in polys.values()) else None,
                          static_actors=static_n,static_clearance_xy_m=static_d if static_n else None,
                          ttc_xy_s=ttc if complete and np.isfinite(ttc) else None,
                          ttc_valid=complete,ttc_censored=complete and not np.isfinite(ttc),
                          ttc_target=soon if complete else None,contacts=len(hits)))
        active,prev=hits,centers
    valid=np.array([v["ttc_valid"] for v in trace],bool)
    low=np.array([v["ttc_xy_s"] is not None and v["ttc_xy_s"]<level for v in trace],bool)
    exposure=dt[valid[:-1]].sum()
    risk=dt[low[:-1]].sum()
    minimum=lambda key:min((v[key] for v in trace if v[key] is not None),default=None)
    diagnostics=dict(object_frame_mismatches=mismatch,direction_mismatches=direction_mismatch,
          contact_samples=sum(v["contacts"] for v in trace),
          maximum_concurrent_contacts=max(v["contacts"] for v in trace),shape_adaptation_needed=sorted(missing),
          contact_onsets=len(events),contact_speed_known=sum(e["relative_mps"] is not None for e in events),
          min_clearance_xy_m=minimum("clearance_xy_m"),
          static_frames=sum(row["static_actors"]>0 for row in trace),
          min_static_clearance_xy_m=minimum("static_clearance_xy_m"),
          min_ttc_xy_s=minimum("ttc_xy_s"),ttc_valid_s=exposure,ttc_low_s=risk if exposure else None,
          ttc_low_share=risk/exposure if exposure else None,ttc_low_episodes=episodes(low) if exposure else None,
          censored_frames=sum(x["ttc_censored"] for x in trace),ttc_cap_s=cap,threshold_s=level)
    zone_results=[dict(zone=z["alias"],**pet(a,b,[r["t_s"] for r in rows])) for z,p,a,b in zone_polys]
    return diagnostics,trace,events,zone_results
