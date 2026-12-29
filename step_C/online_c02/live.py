"""Hooks called synchronously inside a single native runtime session."""
import csv, hashlib, json, os, resource, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import trajectory_from_grpc, polyline_to_grpc_route
from .source import Online, Scope, require, dimensions, to_wire_pose, clock_for, manifest, DT_US
from .world import RearAxle

ROOT=Path('/mnt/c02')
TRACE=Path('/mnt/a-trace')
now=time.perf_counter_ns

def digest(m):return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()
def append(name,data):
    with (ROOT/(name+'.jsonl')).open('a') as f:
        f.write(json.dumps(data,allow_nan=False,default=lambda v:v.item())+'\n')

def start(driver,u,skip):
    begin=now()
    mode=os.environ['C02_MODE']
    require(mode in ('shadow','C') and skip and u.physics_update_mode.name=='EGO_ONLY','interactive traffic')
    require(u.skip_driver_during_force_gt and u.planner_delay_us==0 and not u.send_recording_ground_truth,'unsupported rollout')
    require(str(u.nre_uuid)==os.environ['C02_ASSET'],'wrong live scene')
    clock=clock_for(u.render_start_timestamp_us,u.first_policy_timestamp_us,u.end_timestamp_us,
                    u.force_gt_duration_us,u.control_timestep_us,u.n_sim_steps)
    require(clock.first==u.closed_loop_start_us and clock.source_last==u.end_timestamp_us and clock.intervals>0,'boundary')
    require(manifest(clock)==json.loads(os.environ['C02_CLOCK']),'precommitted boundary mismatch')
    scope=Scope(str(u.nre_uuid)+'.usdz',str(u.rollout_uuid),os.environ['C02_REVISION'])
    online=Online(scope,clock,u.traffic_objs,u.vector_map,dimensions(u.ego_aabb),to_wire_pose(u.transform_ego_coords_ds_to_aabb))
    driver.c02=online
    driver.c02_mode=mode
    driver.c02_index=0
    driver.c02_response=None
    raw=dict(mode=mode,scope=vars(scope),clock=manifest(clock),world_sha=online.signature,actors=online.source.catalog,
             size=online.backend.dims.tolist(),offset=online.backend.offset.tolist(),setup_ns=now()-begin)
    with (ROOT/'start.json').open('x') as f:json.dump(raw,f,default=lambda v:v.item(),indent=2)
    return clock.last

def current(t,session):
    (path,)=TRACE.glob('model-*.jsonl')
    with path.open() as f:driver=json.loads(f.readlines()[-1])
    require(driver['t0_us']==t and not driver['fallback'],'stale prediction')
    # Only the just-completed SDK arrays are read. No previous or future plan fields.
    with np.load(TRACE/f'sdk_{t}.npz',allow_pickle=False) as ar:
        xyz=ar['xyz'].astype(float);rot=ar['rot'].astype(float)
    path=Path('/mnt/log_dir/controller')/f'alpasim_controller_{session}.csv'
    with path.open() as f:state=list(csv.DictReader(f))[-1]
    require(int(state['timestamp_us'])==t,'unflushed actuator state')
    return xyz,rot,int(driver['index']),float(state['front_steering_angle']),float(state['acceleration'])

def select(driver,state,step_start_us,route,dynamic,original):
    begin=now()
    t=int(step_start_us)
    env=driver.c02
    u=state.unbound
    i=env.clock.index(t)
    sig=env.scope.session
    require(sig==u.rollout_uuid and i==driver.c02_index,'session or step')
    tx,response=driver.c02_response
    require(t==tx and response.trajectory.poses,'driver response')
    sample=response.debug_info.sampled_trajectories
    xyz,rot,edge,delta,a0=current(t,sig)
    require(len(sample)==6 and sample[edge]==response.trajectory,'selected payload')
    real=state.ego_trajectory
    estimated=state.ego_trajectory_estimate
    require(int(real.timestamps_us[-1])==int(estimated.timestamps_us[-1])==t,'stale current rig')
    rig=to_wire_pose(real.last_pose)
    est=estimated.last_pose
    mism=[]
    for k,msg in enumerate(sample):
        local=trajectory_from_grpc(msg).transform(est.inverse())
        require(np.array_equal(local.timestamps_us,t+np.arange(65)*DT_US),'plan timestamps')
        gap=np.linalg.norm(local.positions[1:]-xyz[k],axis=1)
        ang=(Rotation.from_quat(local.quaternions[1:]).inv()*Rotation.from_matrix(rot[k])).magnitude()
        mism.append([float(gap.max()),float(ang.max())])
    require(np.max(mism)<.001,('inconsistent prediction',mism))
    require(route is not None,'missing route message')
    line=polyline_to_grpc_route(route,t)
    nav=np.array([[w.x,w.y,w.z] for w in line.waypoints],float).reshape(-1,3)
    v=float(dynamic.linear_velocity.x)
    require(np.isfinite([v,delta,a0]).all(),'invalid state')
    query=now()
    future=env.world.snapshot(RearAxle(env.scope,t,rig))
    winner,s,prog,out=env.choose(future,xyz,rot,edge,v,delta,a0,nav)
    ready=now()
    last=not env.clock.issue_control(t)
    publish=edge if driver.c02_mode=='shadow' else winner
    plan=original if publish==edge else trajectory_from_grpc(sample[publish])
    target=ROOT/f'choice_{i:03d}.npz'
    with target.open('xb') as file:
        np.savez(file,rig=rig,est=to_wire_pose(est),route=nav,control=[v,delta,a0],sdk_xyz=xyz,sdk_rot=rot,
           advance=np.array(prog.advances_m,dtype=float),S=s.s,Q=s.q,q=s.quality,
           F=s.dynamics.feasible,V=s.dynamics.violation,comfort=s.dynamics.comfort,safety=s.safety,
           progress=s.progress_term,first_c=s.first_collision_tick,first_r=s.first_road_tick,**out['layers'])
    hard=hashlib.sha256(target.read_bytes()).hexdigest()
    append('choices',dict(session=sig,t0_us=t,step=i,edge=edge,winner=winner,terminal=last,sent=None if last else publish,
        payloads=[digest(m) for m in sample],edge_hash=digest(response.trajectory),proposal_hash=digest(sample[publish]),
        rig=rig.tolist(),control=[v,delta,a0],first=int(future.times[0]),last=int(future.times[-1]),input_ns=begin,
        query_ns=query,ready_ns=ready,sha256=hard,progress_ok=prog.available,issues=prog.issues,
        p_ref=prog.reference_m,sdk_max=np.max(mism,axis=0).tolist(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        meta=out['meta'],frozen_ns=now()))
    driver.c02_index+=1
    driver.c02_response=None
    return plan

def sending(request):
    append('sent',dict(session=request.session_uuid,t0_us=int(request.state.timestamp_us),future_us=int(request.future_time_us),
            reference_hash=digest(request.planned_trajectory_in_rig),send_ns=now()))

def returned(request,response):
    append('done',dict(session=request.session_uuid,t0_us=int(request.state.timestamp_us),future_us=int(request.future_time_us),
          n_fail=int(response.solver_stats.failed_solve_count),done_ns=now()))
