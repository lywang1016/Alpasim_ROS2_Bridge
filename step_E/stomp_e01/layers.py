"""Static spatial layer adapter. Only map geometry and the current static boxes enter."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import subprocess
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from ..path_cost import Layer, footprints, Rejected
from ..path_cost.spatial import require

ROOT=Path(__file__).resolve().parent
LOW=np.array([-80.,-80.])
HIGH=np.array([240.,80.])


@lru_cache(None)
def library():
    with tempfile.TemporaryDirectory(prefix='stomp-e01-') as temp:
        target=Path(temp)/'layers.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'geometry.cpp'),
                         '-o',str(target)],check=True)
        lib=ct.CDLL(str(target))
    vec=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.spatial_layers.argtypes=[ct.c_int,vec,vec,ct.c_double,ct.c_int,vec,vec,ct.c_int,vec,vec,vec]
    lib.spatial_layers.restype=None
    return lib


def f64(x):
    a=np.ascontiguousarray(x,dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite geometry')
    return a


def close(a):
    return f64(np.concatenate((a,a[:,:1,:]),axis=1))


def rect(xy,yaw,dims):
    base=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])[None,:,:]*dims[:,None,:2]*.5
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.stack((c,-s,s,c),axis=-1).reshape(-1,2,2)
    return xy[:,None,:]+base@np.swapaxes(rot,1,2)


class Map:
    def __init__(self,edge,split,lane,extent):
        edge,lane,extent=map(f64,(edge,lane,extent))
        cut=np.asarray(split)
        require(edge.ndim==2 and edge.shape[1]==3 and lane.ndim==2 and lane.shape[1]==3
                and extent.shape==(6,) and (extent[3:5]>extent[:2]).all(),'map format')
        require(cut.ndim==1 and cut.dtype.kind in 'iu' and len(cut)>1 and cut[0]==0
                and cut[-1]==len(edge) and (np.diff(cut.astype('i8'))>=2).all(),'edge splits')
        active=np.linalg.norm(np.diff(edge[:,:2],axis=0),axis=1)>1e-7
        active[cut[1:-1]-1]=False
        self.edges=np.stack((edge[:-1][active],edge[1:][active]),axis=1)
        require(len(self.edges)>0,'no road rails')
        pts=self.edges.reshape(-1,3)
        self.ends=(cKDTree(pts).query(pts,k=2)[0][:,1]>.25).reshape(-1,2)
        self.anchors=np.vstack((lane,edge))
        self.tree=cKDTree(self.anchors)
        self.extent=extent


class Scene:
    """Build once per decision. No file lookup and no dynamic tracks in this interface."""
    def __init__(self,mp,rig,dims,offset,poses,sizes,*,parent_u=None,rear_z=None):
        self.map=mp
        self.rig,self.dims,self.offset=map(f64,(rig,dims,offset))
        require(self.rig.shape==(7,) and abs(np.linalg.norm(self.rig[3:])-1.)<1.e-4 and
                self.dims.shape==(3,) and self.dims.min()>0 and self.offset.shape==(3,),
                'rig calibration')
        self.rot=Rotation.from_quat(self.rig[3:]).as_matrix()
        self.u=None if parent_u is None else f64(parent_u)
        self.z=None if rear_z is None else f64(rear_z)
        require((self.u is None and self.z is None) or (self.u is not None and self.z is not None
                and self.u.shape==self.z.shape and self.u.ndim==1 and (np.diff(self.u)>0).all()),
                'spatial height support')
        seg=(mp.edges-self.rig[:3])@self.rot
        yes=((seg[:,:,:2].min(1)<HIGH)&(seg[:,:,:2].max(1)>=LOW)).all(1)
        self.lines=f64(seg[yes,:,:2])
        self.meta=f64(np.column_stack((mp.edges[yes].reshape(-1,6),mp.ends[yes])))
        require(np.linalg.norm(np.diff(self.lines,axis=1),axis=2)>1e-9,'projected line singular')
        poses,sizes=f64(poses),f64(sizes)
        require(poses.shape==(len(poses),7) and sizes.shape==(len(poses),3)
                and (sizes>0).all(),'static geometry dimensions')
        if len(poses):
            require(np.abs(np.linalg.norm(poses[:,3:],axis=1)-1.)<1e-4,'object orientation')
            ctr=(poses[:,:3]-self.rig[:3])@self.rot
            orient=self.rot.T@Rotation.from_quat(poses[:,3:]).as_matrix()
            boxes=rect(ctr[:,:2],np.arctan2(orient[:,1,0],orient[:,0,0]),sizes)
            yes=((boxes.min(1)<HIGH)&(boxes.max(1)>=LOW)).all(1)
            self.objects=close(boxes[yes])
            self.heights=f64(np.column_stack((poses[yes,2],sizes[yes,2])))
        else:
            self.objects=np.empty((0,5,2))
            self.heights=np.empty((0,2))
        self.lib=library()

    def query(self,body,center_z):
        body=f64(body)
        n=len(body)
        require(n>0 and body.shape==(n,4,2),'footprint shape')
        z=np.broadcast_to(f64(center_z),(n,))
        require(((body>=LOW+10.25)&(body<HIGH-10.25)).all(),'BEV coverage')
        c=body.mean(axis=1)
        local=np.concatenate((c[:,None,:],body),axis=1)
        world=np.dstack((local,np.broadcast_to(z[:,None],(n,5))))@self.rot.T+self.rig[:3]
        extent=self.map.extent
        require(((world[:,1:,:2]>=extent[:2]+2.25)&(world[:,1:,:2]<extent[3:5]-2.25)).all(),
                'road extent rm5')
        dist,ind=self.map.tree.query(world)
        require(((dist<=6.)&(np.abs(self.map.anchors[ind,2]-world[:,:,2])<=3.)).all(),
                'map support rm6')
        out=np.empty((n,7))
        self.lib.spatial_layers(n,close(body),f64(world[:,0]),self.dims[2],
             len(self.lines),self.lines,self.meta,len(self.objects),self.objects,self.heights,out)
        if (out[:,4:6]>0).any():
            raise Rejected('masks om%s rm%s'%(int(out[:,4].max()),int(out[:,5].max())))
        return Layer(out[:,0],out[:,1],out[:,4]==0),Layer(out[:,2],out[:,3],out[:,5]==0,out[:,6]>0)

    def __call__(self,p):
        body=footprints(p,*self.dims[:2],self.offset[:2])
        if self.z is not None:
            require(p.u[0]>=self.u[0] and p.u[-1]<=self.u[-1]+1e-7,'height extrapolation')
            z=np.interp(p.u,self.u,self.z)+self.offset[2]
        else:
            z=self.offset[2]
        return self.query(body,z)
