"""Contract test for the native adapter with typed in-memory stand-ins only."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import sys
import tempfile
import numpy as np
from a_pilot import native


class Pose:
    vec3=[0.,0.,0.]
    def inverse(self):
        return self


class Trajectory:
    def __init__(self,t,offset=0):
        self.timestamps_us=np.asarray(t,np.int64)
        self.positions=np.zeros((len(t),3))
        self.positions[:,0]=np.asarray(t)*1e-6
        self.positions[:,1]=offset
        self.quaternions=np.zeros((len(t),4))
        self.quaternions[:,3]=1
        self.offset=offset
    def transform(self,*args,**kwargs):
        return self
    def get_pose(self,i):
        return Pose()
    def interpolate_to_timestamps(self,t):
        return Trajectory(np.asarray(t,np.int64),self.offset)
    def SerializeToString(self,deterministic=True):
        return f"{self.offset} {self.timestamps_us[0]}".encode()


class Msg:
    def __init__(self,key,thing):
        self.key=key
        setattr(self,key,thing)
    def WhichOneof(self,k):
        return self.key


class NativeReader(TestCase):
    def test_in_memory_adapter(self):
        now=2_000_000
        grid=now+np.arange(65)*100000
        allts=np.arange(22)*100000
        plans=[Trajectory(grid,i) for i in range(6)]
        sim=NS(timestamps_us=allts,actor_trajectories={"EGO":Trajectory(allts),"EXT":Trajectory(allts,8)},
           ego_recorded_ground_truth_trajectory=Trajectory(allts),
           driver_responses=NS(per_timestep_driver_responses=[NS(now_time_us=now,time_query_us=now+100000,
                  sampled_trajectories=plans,selected_trajectory=plans[4])]))
        calibs=[NS(logical_id=i,ListFields=lambda:[(NS(name="intrinsics"),None),(NS(name="rig_to_camera"),None)])
                for i in range(6)]
        stream=[Msg("available_cameras_return",NS(available_cameras=calibs)),
                Msg("driver_session_request",NS(random_seed=0)),
                Msg("rollout_metadata",NS(version_ids=NS(ListFields=lambda:[]),actor_definitions=NS(actor_aabb=[]),
                     session_metadata=NS(control_timestep_us=100000),force_gt_duration=2000000)),
                Msg("driver_ego_trajectory",NS(trajectory=NS(poses=[NS(timestamp_us=now,pose=Pose())]))),
                Msg("driver_return",NS(trajectory=plans[4],debug_info=NS(sampled_trajectories=plans))),
                Msg("controller_request",NS(state=NS(timestamp_us=now,pose=Pose()),future_time_us=now+100000,
                        planned_trajectory_in_rig=plans[4],coerce_dynamic_state=False)),
                Msg("controller_return",NS(states=[NS(timestamp_us=now+100000,dynamic_state=[0])],
                                           HasField=lambda k: k=="solver_stats",solver_stats=NS(failed_solve_count=0,solve_count=1)))]
        for t in allts:
            for i in range(6):
                stream.append(Msg("driver_camera_image",NS(camera_image=NS(logical_id=i,frame_start_us=t,
                         frame_end_us=t+30000,image_bytes=b"fixture"))))
        inp=NS(ego_coords_rig_to_aabb_center=Pose(),ego_aabb_x_m=5,ego_aabb_y_m=2,ego_aabb_z_m=1)
        acc=NS(handle_message=lambda x:None,build_scenario_eval_input=lambda **kw:inp)
        mods={
          "alpasim_utils.artifact":NS(Artifact=lambda p:NS(map={},traffic_objects={})),
          "eval.schema":NS(EvalConfig=object),
          "omegaconf":NS(OmegaConf=NS(merge=lambda *a:NS(),structured=lambda a:a,load=lambda a:a)),
          "eval.accumulator":NS(EvalDataAccumulator=lambda cfg:acc),
          "eval.data":NS(SimulationResult=NS(from_scenario_input=lambda a,b:sim)),
          "alpasim_utils.geometry":NS(pose_from_grpc=lambda x:x,trajectory_from_grpc=lambda x:x,
              dynamic_state_to_array=lambda x:x),
          "google.protobuf.json_format":NS(MessageToDict=lambda *a,**kw:{"test":1})}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,mods),patch.object(native,"messages",return_value=stream):
            out=Path(tmp)
            x,q,_,_,info=native.read_world({"config":"test","asl":"test"},"test",out)
            self.assertTrue(q["alignment_ok"] and q["camera_checks"] and q["gt_present"])
            self.assertEqual(q["expected_prefix"],20)
            self.assertEqual(q["actors"],1)
            self.assertEqual(q["unique_matches"],1)
            self.assertEqual(x["wire_rig"].shape,(1,6,64,3))
            self.assertEqual(x["a_idx"].tolist(),[4])
            self.assertEqual(int(x["stored_world_mask"].sum()),1)
            with np.load(out/"actors.npz",allow_pickle=False) as z:
                self.assertEqual(z["offsets"].tolist(),[0,22])
            self.assertEqual(info[0]["id"],"EXT")
