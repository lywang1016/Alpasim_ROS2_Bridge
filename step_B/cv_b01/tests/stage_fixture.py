"""Two synthetic decisions, exercising the full disk/reader contract inside a temp dir."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

from step_B.cv_b01 import a01r_io as io, predict_local as predict, assess_local as assess
from step_C.online_c02.clock import Clock,DT_US,ProtocolError
from step_C.online_c02.world import Scope


def check_stages(test,grid):
    t = 9_193_100_438
    scope = Scope("synthetic.usdz","synthetic_session","test_cal")
    clock = Clock(t,t+64*DT_US,t+65*DT_US)
    meta = lambda run: (scope,clock,{"agent":(0,[4.,2.,1.5])},[1,1])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root,cache,res = work/"sample",work/"cache",work/"result"
        job = root/"raw/synthetic"
        for f in (cache,res/"replay",job):
            f.mkdir(parents=True)
        io.write(root/"raw/jobs.csv",[dict(run="SYN",batch_id=root.name,job_dir="synthetic")])
        mock_asl = job/"fixture"
        mock_asl.write_text("synthetic")
        (job/"binding.json").write_text(json.dumps({"asl_sha256":io.digest(mock_asl)}))
        def messages(path):
            test.assertEqual(path,mock_asl)
            yield NS(rollout_metadata=NS(
                session_metadata=NS(session_uuid=scope.session,nre_uuid="synthetic"),
                actor_definitions=NS(actor_aabb=[NS(actor_id="agent",aabb=NS(size_x=4,size_y=2,size_z=1.5))])))
            for i in range(-21,clock.nodes):
                pose = NS(vec3=np.array([13+.1*i,0.,1.]),quat=np.array([0.,0.,0.,1.]))
                other = NS(actor_id="agent",actor_pose=pose)
                frame = NS(timestamp_us=t+i*DT_US,actor_poses=[other,NS(actor_id="EGO")])
                yield NS(WhichOneof=lambda _: "actor_poses",actor_poses=frame)
            raise AssertionError("read past last tick")
        native = NS(layout=lambda _:{"asl":mock_asl},messages=messages)
        geo = NS(pose_from_grpc=lambda x:x)
        dep = {"a_pilot.native":native,"alpasim_utils.geometry":geo,"grid":grid}
        path = cache/"SYN.npz"
        (cache/"SYN_meta.json").write_text(json.dumps(dict(scene=scope.scene,session=scope.session,
                    asset_sha=scope.source_revision,surface_vertices=0)))
        ts = np.arange(t,t+65*DT_US,DT_US,dtype=np.int64)
        xyz = np.zeros((2,6,64,3))
        xyz[:,:,:,0] = np.arange(6,0,-1)[:,None]*np.arange(1,65)/10
        plans = dict(ts=ts,xyz=xyz,rig=np.tile([0,0,0,0,0,0,1.],(2,1)),control=[[3,0,0]]*2,
                     rot=np.broadcast_to(np.eye(3),(2,6,64,3,3)),
                     route=np.tile(np.c_[np.arange(20)*4,np.zeros((20,2))],(2,1,1)),
                     dims=[4,2,1.5],offset=[0,0,1],extent=[-100,-30,-3,110,30,3],
                     edge=[[-10,2.75,0],[60,2.75,0],[-10,-2.75,0],[60,-2.75,0]],
                     split=[0,2,4],lane=np.c_[np.arange(-10,61),np.zeros((71,2))])
        np.savez(path,**plans)  # Deliberately no truth poses, C winners or C distances.
        out = work/"forecast"
        with patch.dict(sys.modules,dep), patch.multiple(predict,RUNS=("SYN",),metadata=meta), \
                patch.multiple(assess,RUNS=("SYN",),metadata=meta),redirect_stdout(StringIO()):
            predict.predict(root,work,out)
            test.assertEqual(len(io.read(out/"decisions.csv")),2)
            test.assertTrue((out/"sealed.json").is_file())
            # The planted future moves at exactly 1 m/s. Identical geometry gives IoU 1.
            actors = np.array([[[13+i/10,0,1,0,0,0,1]] for i in range(66)])
            np.savez(path,**plans,actors=actors,valid=np.ones(66,bool),sizes=[[4,2,1.5]],channel=[0])
            obs = np.full((65,6,64),np.nan)
            road = obs.copy()
            rows = []
            for i in range(2):
                z = io.load_fields(out/"SYN"/f"{i:03d}.npz","obs road winner")
                obs[i], road[i] = z["obs"],z["road"]
                rows.append(dict(run="SYN",t0_us=ts[i],step=i,winner=int(z["winner"]),edge_idx=1))
            io.write(res/"replay/decisions.csv",rows)
            np.savez(res/"inputs.npz",run=["SYN"]*65,t0_us=ts,edge_idx=[1]*65,obs=obs,road=road)
            lock = {s:io.digest(res/s) for s in ("inputs.npz","replay/decisions.csv")}
            (res/"lock.json").write_text(json.dumps(dict(files=lock)))
            assess.audit(work,out,work/"audit")
            test.assertEqual(len(io.read(work/"audit/candidates.csv")),12)
            for row in io.read(work/"audit/horizons.csv"):
                test.assertEqual(float(row["raw_iou"]),1.)
            with (out/"decisions.csv").open("a") as stream:
                stream.write("changed")
            with test.assertRaisesRegex(ProtocolError,"changed before assessment"):
                assess.audit(work,out,work/"audit_2")
