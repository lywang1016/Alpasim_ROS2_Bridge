"""Optional, evidence-backed project metrics. An absent annotation never means zero violations."""
import numpy as np
from .common import require
from .metrics import stats
from .score import pdms_style


def summarize(ann, rows, trace, geo, protocol):
    idx={r["ts"]:i for i,r in enumerate(rows)}
    dt=np.diff([r["ts"] for r in rows])*1e-6
    mapped={}
    for x in ann.get("frames",[]):
        t=int(x["t_us"])
        require(t in idx and t not in mapped,"Unknown or duplicate annotation clock")
        mapped[t]=x
    def field(k):
        return np.array([mapped.get(t,{}).get(k,None) for t in idx],float)
    signed=field("drivable_margin_m")
    surface=np.isfinite(signed)
    legal=field("route_s_m")
    ref=field("legal_reference_s_m")
    limits=field("speed_limit_mps")
    sp=np.asarray([r["speed_mps"] for r in trace])
    valid=np.isfinite(limits)&(limits>0)
    ds=sp-limits
    f=dict(road_margin_m=stats(signed),
           offroad_depth_peak_m=max(0,-min(signed[surface])) if surface.any() else None,
           surveyed_road_s=float(dt[surface[:-1]].sum()),
           excess_mps_peak=max(0,max(ds[valid])) if valid.any() else None,
           known_limit_s=dt[valid[:-1]].sum(),
           speeding_s=dt[(valid&(ds>0))[:-1]].sum() if valid.any() else None)
    f["speeding_share"]=f["speeding_s"]/f["known_limit_s"] if f["known_limit_s"] else None
    wrong=[r.get("wrong_lane") for r in rows]
    f["native_wrong_lane_s"]=sum(t for t,v in zip(dt,wrong) if v) if all(v in (0,1) for v in wrong) else None
    f["opportunities"]={}
    for name in ("red_light","stop","yield","lane_crossing","lane_keep","unnecessary_stop","task"):
        applicable=[v for v in ann.get("opportunities",[]) if v["type"]==name]
        outcomes=[v["success"] for v in applicable if isinstance(v.get("success"),bool)]
        delays=[v["delay_s"] for v in applicable if v.get("delay_s") is not None]
        require(all(np.isfinite(d) and d>=0 for d in delays),"Invalid delay")
        f["opportunities"][name]=dict(recorded=len(applicable),scored=len(outcomes),
                    failure_rate=1-sum(outcomes)/len(outcomes) if outcomes else None,delay_s=stats(delays))
    # This profile is intentionally named a local proxy. Native score is never overwritten.
    nc=int(not any(r["fault"] for r in rows))
    dac=int(min(signed)>=0) if surface.all() else None
    ep=None
    if np.isfinite(legal).all() and np.isfinite(ref).all():
        f["legal_progress_m"]=legal[-1]-legal[0]
        f["legal_reference_m"]=ref[-1]-ref[0]
        if f["legal_reference_m"]>protocol["min_reference_m"]:
            ep=float(np.clip(f["legal_progress_m"]/f["legal_reference_m"],0,1))
    # Omit the first interval (backward velocity unavailable). Require remaining exposure.
    ttc=None
    if len(dt)>1 and geo["ttc_valid_s"]+1e-7>=dt[1:].sum() and not geo["shape_adaptation_needed"]:
        ttc=int(geo["ttc_low_episodes"]==0)
    cc=protocol.get("comfort_bounds",{})
    comfort=None
    if set(cc)>={"a_lon_mps2","a_lat_mps2","jerk_lon_mps3","jerk_lat_mps3","yaw_rate_radps","yaw_acc_radps2"}:
        comfort=int(all(lo<=p[k]<=hi for k,(lo,hi) in cc.items() for p in trace))
    f["pdms_style_local"]=pdms_style(dict(NC=nc,DAC=dac,TTC=ttc,EP=ep,Comfort=comfort))
    return f
