"""Bind an immutable, non-reactive native traffic session before the first control."""
from dataclasses import asdict
import hashlib
import numpy as np
from alpasim_utils.geometry import pose_from_grpc,pose_to_grpc,trajectory_to_grpc,trajectory_from_grpc,Trajectory
from scipy.spatial.transform import Rotation
from .clock import Clock,DT_US,ProtocolError
from .world import Scope,Actor,RecordedWorld
from .bridge import C01Adapter, rank_for_shadow
from .navigation import polylines,route_progress
import grid,scoring
from common import channel
from dynamics import Initial,sdk_to_rig

def require(ok,detail):
    if not ok:raise ProtocolError(str(detail))

def pose(v):
    return np.r_[v.vec3,v.quat]
def to_wire_pose(v):
    return pose(pose_from_grpc(pose_to_grpc(v)))
def dimensions(aabb):
    b=aabb.to_grpc()
    return [b.size_x,b.size_y,b.size_z]
def manifest(clock):
    return asdict(clock)|dict(last=clock.last,nodes=clock.nodes,intervals=clock.intervals,tail=clock.tail,dt=DT_US)
def clock_for(render,first_policy,source_end,forced,step,steps):
    require(step==DT_US and render==first_policy and forced%DT_US==0,"unsupported native timing")
    plan=int(first_policy)+int(steps)*DT_US
    require(plan<=source_end,'driver outside source support')
    return Clock(int(render)+int(forced),plan-DT_US,plan)

class NativeReplay:
    """TrafficService.simulate_traffic skip branch, sampled without RPC or simulator state changes."""
    def __init__(self,objects,clock):
        self.objects=objects
        self.clock=clock
        self.actors=[]
        self.catalog=[]
        for key in sorted(objects):
            item=objects[key]
            tr=item.trajectory
            life=tr.time_range_us
            require(key==item.track_id and key!='EGO' and len(tr.timestamps_us)>0,'actor identity')
            require(np.all(tr.timestamps_us[1:]>tr.timestamps_us[:-1]),'repeated track clock')
            spec=Actor(key,dimensions(item.aabb),channel(item.label_class),int(life.start),int(life.stop)-1)
            self.actors.append(spec)
            self.catalog.append(asdict(spec)|dict(static=bool(item.is_static),label=str(item.label_class),samples=len(tr.timestamps_us),max_spacing_us=int(np.diff(tr.timestamps_us).max(initial=0))))
    def sample_at_us(self,t):
        require(self.clock.first<=t<=self.clock.source_last and (t-self.clock.first)%DT_US==0,'unsupported frame')
        now=np.array([t],np.uint64)
        values={}
        for key,obj in self.objects.items():
            tr=obj.trajectory
            if t not in tr.time_range_us:continue
            one=tr.interpolate(now)
            wire=trajectory_to_grpc(one)
            msg=wire.poses[0]
            require(msg.timestamp_us==t,'off-grid object')
            # Both the skip-traffic RPC representation and the actor logger serialize poses.
            sample=trajectory_from_grpc(wire).interpolate_pose(t)
            logged=Trajectory.from_poses(now,[sample]).interpolate_poses_list(now)[0]
            values[key]=to_wire_pose(logged)
        return t,values

class Online:
    def __init__(self,scope:Scope,clock,objects,vm,size,offset):
        self.scope=scope
        self.clock=clock
        self.source=NativeReplay(objects,clock)
        self.world=RecordedWorld(scope,clock,self.source.actors,self.source.sample_at_us)
        edge,split=polylines([z.polyline for z in vm.road_edges])
        lane,_=polylines([z.center for z in vm.lanes])
        self.backend=C01Adapter(scope,grid,sdk_to_rig,edge=edge,split=split,lane=lane,extent=vm.extent,
            vehicle_size=size,rig_to_box=offset,road_source='road_edge_proxy')
        self.signature=hashlib.sha256(self.world._series.tobytes()).hexdigest()
    def choose(self,snapshot,xyz,rot,index,v0,delta,a0,route):
        t=snapshot.current.t_us
        out=self.backend.query(snapshot,scope=self.scope,t_us=t,xyz=xyz,rot=rot)
        require(out['known'],('invalid geometry',t,np.unique(out['layers']['om']),np.unique(out['layers']['rm'])))
        ctx=route_progress(route,self.backend.offset,out['centers'])
        pick,s=rank_for_shadow(out,scope=self.scope,t_us=t,edge_idx=index,
            initial=Initial(v0,delta,a0),progress=ctx,scoring=scoring)
        return pick,s,ctx,out

def errors(t1,t2):
    keep=np.isfinite(t1[...,0])
    require(np.array_equal(keep,np.isfinite(t2[...,0])),'ID/lifetime disagreement')
    if not keep.any():return 0.,0.
    x=t1[keep];y=t2[keep]
    angle=(Rotation.from_quat(x[:,3:]).inv()*Rotation.from_quat(y[:,3:])).magnitude()
    return float(np.linalg.norm(x[:,:3]-y[:,:3],axis=1).max()),float(angle.max())
