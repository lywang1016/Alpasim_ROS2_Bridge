import numpy as np
from .common import require

def stats(x, prefix=""):
    y=np.asarray(x,dtype=float).reshape(-1)
    q=y[np.isfinite(y)]
    result=dict(n=int(q.size),size=int(y.size))
    if len(q):
        result.update(rms=np.sqrt(np.mean(q*q)),p95_abs=np.percentile(abs(q),95),
                      peak_abs=max(abs(q)),min=min(q),max=max(q),mean=q.mean())
    return {prefix+k:v for k,v in result.items()}


def yaw(q):
    q=np.asarray(q,dtype=float)
    n=np.linalg.norm(q,axis=-1)
    require(np.all((~np.isfinite(n)) | (np.abs(n-1)<.005)), "Quaternion norm invalid")
    x,y,z,w=np.moveaxis(q/n[...,None],-1,0)
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def angle(x):
    return np.arctan2(np.sin(x),np.cos(x))


def projection(xy,line):
    """Nearest projection in XY. Retain reversals and the first segment on ties."""
    l=np.asarray(line)[:,:2]
    d=np.diff(l,axis=0)
    lengths=np.linalg.norm(d,axis=1)
    origin=np.r_[0.,np.cumsum(lengths)[:-1]]
    nz=lengths>1e-7
    if not np.any(nz):
        return np.full(len(xy),np.nan)
    a=l[:-1][nz]
    d=d[nz]
    norms=lengths[nz]
    res=[]
    for pt in np.asarray(xy)[:,:2]:
        if not np.all(np.isfinite(pt)):
            res.append(np.nan)
            continue
        u=np.clip(((pt-a)*d).sum(axis=1)/norms**2,0,1)
        k=np.argmin(np.linalg.norm(pt-(a+u[:,None]*d),axis=1))
        res.append(origin[nz][k]+u[k]*norms[k])
    return np.array(res)


def episodes(mask):
    mask=np.asarray(mask,dtype=bool)
    return int((mask & ~np.r_[False,mask[:-1]]).sum())


def motion(x, protocol):
    ts=x["t_us"]
    t=(ts-ts[0])*1e-6
    dt=np.diff(t)
    require(len(t)>=5 and np.all(dt>0),"Too few samples or invalid driving clock")
    rig=x["rig"][:,:2]
    psi=np.unwrap(yaw(x["rig_q"]))
    def grad(a):
        return np.gradient(a,t,axis=0,edge_order=2)
    f=np.stack([np.cos(psi), np.sin(psi)],axis=1)
    normal=np.stack([-np.sin(psi),np.cos(psi)],axis=1)
    v=grad(rig)
    a=grad(v)
    speed=np.linalg.norm(v,axis=1)
    along=(v*f).sum(1)
    lat=(v*normal).sum(1)
    ax=(a*f).sum(1)
    ay=(a*normal).sum(1)
    omega=grad(psi)
    curv=np.divide(omega,along,out=np.full_like(omega,np.nan),where=np.abs(along)>.5)
    brake=(ax<=-protocol["hard_brake_mps2"])
    stopped=speed<=protocol["stop_mps"]
    dx=np.linalg.norm(np.diff(rig,axis=0),axis=1)
    dist=float(dx.sum())
    s=projection(x["box"],x["gt_line"])
    ref=projection(x["gt"],x["gt_line"])
    net=s[-1]-s[0]
    reference=ref[-1]-ref[0]
    sig=dict(speed_mps=speed,v_lon_mps=along,v_lat_mps=lat,a_lon_mps2=ax,a_lat_mps2=ay,
        jerk_lon_mps3=grad(ax),jerk_lat_mps3=grad(ay),yaw_rate_radps=omega,
        yaw_acc_radps2=grad(omega),curvature_inv_m=curv)
    flags=dict(stop_s=dt[stopped[:-1]].sum(),stop_episodes=episodes(stopped),
        hard_brake_episodes=episodes(brake),hard_brake_s=dt[brake[:-1]].sum(),
        hard_brake_per_km=1000*episodes(brake)/dist if dist>.001 else None,
        max_deceleration_mps2=max(0,-min(ax)),travel_m=dist,
        along_recorded_net_m=net,reference_net_m=reference,
        relative_net=net/reference if reference>protocol["min_reference_m"] else None,
        max_same_time_gt_displacement_m=float(np.nanmax(np.linalg.norm(x["box"][:,:2]-x["gt"][:,:2],axis=1)))
             if np.isfinite(x["gt"]).all() else None)
    hist={k:stats(v) for k,v in sig.items()}
    margin={}
    for k,(lo,hi) in protocol.get("limits",{}).items():
        z=sig[k]
        ok=np.isfinite(z[:-1])
        over=np.maximum(np.maximum(lo-z,z-hi),0)
        margin[k]=dict(seconds=dt[(over[:-1]>0)&ok].sum(),evaluated_s=dt[ok].sum(),
                       peak_excess=float(np.nanmax(over)) if ok.any() else None)
    trace=[dict(t_us=int(ts[i]),stopped=int(stopped[i]),hard_brake=int(brake[i]),
                projected_m=s[i],ref_projected_m=ref[i],**{k:z[i] for k,z in sig.items()}) for i in range(len(t))]
    return dict(**flags,signals=hist,limit_diagnostics=margin),trace


def plans(x):
    """Comparisons use corrected box-centre XY, not a second copy of the rig shift."""
    a=x["a"][:,:,:2]
    p=x["plans"][:,:,:,:2]
    require(p.shape==(len(a),6,65,2) and len(a)>0,"Unexpected candidate shape")
    t,grid=x["t_us"],x["grid_us"]
    require(np.array_equal(grid,x["origin_us"][:,None]+100000*np.arange(65)),"Incorrect plan times")
    loc=np.searchsorted(t,grid)
    ix=np.minimum(loc,len(t)-1)
    on=(loc<len(t)) & (t[ix]==grid)
    gt=x["gt"][ix,:2]
    ok=on & np.isfinite(gt).all(2)
    e=np.linalg.norm(a-gt,axis=-1)
    ce=np.linalg.norm(p-gt[:,None,:,:],axis=-1)
    va=10*np.diff(a,axis=1)
    vg=10*np.diff(gt,axis=1)
    vp=10*np.diff(p,axis=2)
    ap=10*np.diff(va,axis=1)
    heading=yaw(x["a_q"])
    hgt=yaw(x["gt_q"])[ix]
    # Require every future sample, not just the endpoint. Hold the 6.4 s roots fixed.
    matched=ok.all(axis=1)
    true_origin=x["box"][ix[:,0],:2]
    delta0=true_origin-gt[:,0]
    root_gap=np.linalg.norm(delta0,axis=1)
    relative=np.linalg.norm((a-true_origin[:,None,:])-(gt-gt[:,:1]),axis=-1)
    check=np.linalg.norm(a[:,0]-true_origin,axis=1)
    out={"matched_windows":[],"initial_bias_m":stats(root_gap[ok[:,0]]),
         "plan_origin_to_box_m":stats(check[ok[:,0]])}
    by_decision=[dict(i=i,t_us=int(u),matched_64=bool(matched[i]),
                      t0_box_to_gt_m=root_gap[i] if ok[i,0] else None,
                      t0_plan_to_box_m=check[i] if on[i,0] else None) for i,u in enumerate(x["origin_us"])]
    for h in (10,20,30,64):
        good=ok[:,:h+1].all(1)
        sub=dict(ADE_m=e[:,1:h+1].mean(1),FDE_m=e[:,h],minADE6_m=ce[:,:,1:h+1].mean(2).min(1),
                 minFDE6_m=ce[:,:,h].min(1),end_heading_error_rad=angle(heading[:,h]-hgt[:,h]),
                 end_speed_error_mps=np.linalg.norm(va[:,h-1],axis=1)-np.linalg.norm(vg[:,h-1],axis=1))
        out[f"{h/10:g}s"]=dict(valid=int(good.sum()),total=len(a),**{k:stats(y[good]) for k,y in sub.items()})
        require(np.all(~matched | good),"Common roots outside shorter horizon")
        def avg(v,mask):
            return float(v[mask].mean()) if mask.any() else None
        rel_ade=relative[:,1:h+1].mean(axis=1)
        rel_fde=relative[:,h]
        dropped=good & ~matched
        out["matched_windows"].append(dict(
            horizon_s=h/10,all_n=int(good.sum()),matched_n=int(matched.sum()),
            all_ADE_m=avg(sub["ADE_m"],good),all_FDE_m=avg(sub["FDE_m"],good),
            matched_ADE_m=avg(sub["ADE_m"],matched),matched_FDE_m=avg(sub["FDE_m"],matched),
            all_t0_mean_m=avg(root_gap,good),matched_t0_mean_m=avg(root_gap,matched),
            all_t0_p95_m=stats(root_gap[good]).get("p95_abs"),
            matched_t0_p95_m=stats(root_gap[matched]).get("p95_abs"),
            all_displacement_ADE_m=avg(rel_ade,good),all_displacement_FDE_m=avg(rel_fde,good),
            matched_displacement_ADE_m=avg(rel_ade,matched),matched_displacement_FDE_m=avg(rel_fde,matched),
            excluded_n=int(dropped.sum()),excluded_t0_mean_m=avg(root_gap,dropped),
            excluded_ADE_m=avg(sub["ADE_m"],dropped),excluded_FDE_m=avg(sub["FDE_m"],dropped),
            basis="derived"))
        for j,r in enumerate(by_decision):
            r.update({f"{k}_{h}":v[j] if good[j] else None for k,v in sub.items()})
    ii,jj=np.triu_indices(6,k=1)
    diff=np.linalg.norm(p[:,ii,1:]-p[:,jj,1:],axis=-1)
    sp=np.linalg.norm(vp,axis=-1)
    pairs=grid[1:,1:64]==grid[:-1,2:]
    match=pairs.all(1)
    out["continuity"]=dict(valid_pairs=int(match.sum()),
        plan_position_change_m=stats(np.linalg.norm(a[1:,1:64]-a[:-1,2:],axis=-1)[match]),
        velocity_change_mps=stats(np.linalg.norm(va[1:,:63]-va[:-1,1:],axis=-1)[match]),
        acceleration_change_mps2=stats(np.linalg.norm(ap[1:,:62]-ap[:-1,1:],axis=-1)[match]),
        pairwise_plan_m=stats(diff),pairwise_endpoint_m=stats(diff[:,:,-1]),
        pairwise_speed_mps=stats(sp[:,ii]-sp[:,jj]))
    valid=on[:,0]&on[:,1]
    actual=x["box"][ix[:,1],:2]
    vreal=(actual-x["box"][ix[:,0],:2])*10
    offset=actual-a[:,1]
    lat_shift=offset[:,1]*np.cos(heading[:,1])-offset[:,0]*np.sin(heading[:,1])
    out["executed_first_step"]=dict(n=int(valid.sum()),xy_m=stats(np.linalg.norm(offset,axis=1)[valid]),
          lateral_m=stats(lat_shift[valid]),speed_mps=stats((np.linalg.norm(vreal,axis=1)-np.linalg.norm(va[:,0],axis=1))[valid]))
    return out,by_decision
