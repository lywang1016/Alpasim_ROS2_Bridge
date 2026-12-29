"""Run with a local copy of the verified C01/BEV01 span.cpp. Synthetic traffic only."""
from pathlib import Path
import ctypes as ct
import hashlib
import subprocess
import sys
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation

from step_C.online_c02.clock import Clock, DT_US as D
from step_C.online_c02.world import Actor, RearAxle, RecordedWorld, Scope, RES, LOW
from step_C.online_c02.probe import raster

EXPECTED = '0c81446b8ac69b31b5d7c2a91955329cf8f262ec50182d742296e8fdddad6e12'


def span(path, tmp):
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=EXPECTED:
        raise ValueError("use the original C01 span.cpp")
    src=tmp/'span.cpp'
    src.write_bytes(b)
    so=tmp/'kernel.so'
    subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared',str(src),'-o',str(so)],check=True)
    lib=ct.CDLL(str(so))
    fp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.occupied.argtypes=[fp,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_int,ip,ct.c_int]
    lib.occupied.restype=ct.c_int
    def cells(p):
        x=np.ascontiguousarray(p,float)
        if len(x) not in (2,5) or x.shape!=(len(x),2) or not np.isfinite(x).all():
            raise ValueError("bad shape for span")
        size=int(np.prod(np.ceil(np.ptp(x,axis=0)/RES)+4))
        arr=np.empty((size,2),np.int32)
        n=lib.occupied(x,len(x),RES,0.,0.,0,arr,size)
        if not 0<=n<=size:
            raise ValueError("span size")
        return arr[:n]
    return cells


def run(cells):
    scope=Scope("synthetic","branch-A","known_source")
    start=9_193_100_438
    clock=Clock(start,start+175*D,start+176*D)
    actor=Actor("car",(4.,2.,1.6),0,start+D,start+176*D)
    q=Rotation.from_euler('z',90,degrees=True).as_quat()
    def get_frame(t):
        return t,{"car":np.r_[10.,25.+(t-start)/D*.25,2.,q]}
    world=RecordedWorld(scope,clock,[actor],get_frame)
    road=np.array([[[13.,12.,1.],[13.,52.,1.]]])
    for offset,y in [(0,20.),(0,21.),(112,20.)]:
        s=world.snapshot(RearAxle(scope,start+offset*D,np.r_[10.,y,1.,q]))
        records=list(raster(s,road,cells))
        if len(records)!=65 or records[-1].kind!='road':
            raise ValueError('missing road or actors')
        for k,rec in enumerate(records[:64],1):
            x=25.-y+(offset+k)*.25
            if rec.tick!=k or rec.raw.shape!=(128,2):
                raise ValueError('tick or raster area')
            centres=LOW+(rec.raw+.5)*RES
            np.testing.assert_allclose(centres.mean(axis=0),[x,0.],atol=1e-9)
            # For this aligned 16 x 8 rectangle, an independent Euclidean
            # distance calculation checks all potentially expanded cells.
            lo,hi=rec.raw.min(0),rec.raw.max(0)
            i,j=np.mgrid[lo[0]-3:hi[0]+4,lo[1]-3:hi[1]+4]
            p=np.column_stack((i.ravel(),j.ravel()))
            expected=p[np.linalg.norm(p-np.clip(p,lo,hi),axis=1)*RES<=.5]
            np.testing.assert_array_equal(rec.margin,expected)
        # A road precisely on y=-3 m covers both adjacent rows.
        if set(records[-1].raw[:,1])!={307,308}:
            raise ValueError("road supercover changed")
        print(f'PASS step={offset} rig_y={y} 64 actor footprints + static road, raw and margin')
    print("Synthetic span probe. Runtime, motion controller and scene data not involved.")


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        run(span(Path(sys.argv[1]),Path(d)))
