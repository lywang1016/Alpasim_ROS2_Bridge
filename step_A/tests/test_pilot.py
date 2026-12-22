"""Synthetic unit and integration tests only. No simulator, model or network."""
from pathlib import Path
import csv
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import zipfile
import numpy as np
from a_pilot import cache, metrics, native, pipeline, capture, telemetry, geometry, score
from a_pilot.common import savej, table, readj, digest

BASE=Path(__file__).resolve().parents[1]
PROT=BASE/"protocol.json"
CONF={"scene_score":{"progress_saturation_threshold":.8,"min_gt_distance_for_full_score_m":5},
      "aggregation_modifiers":{"max_dist_to_gt_trajectory":4}}
UID="asset-alpha"
T0=2300000
G=77.4302635512
P=1.2779786604
N=177
def fake_usdz(p):
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("sample.usda", "#usda 1.0\n")

def sample_rows():
    for i in range(-23,178):
        m={k:0 for k in score.FLAGS}
        m.update(eval_relevant=int(i>=0),gt_dist_traveled_m=G,progress_rel_to_total=P,
                 dist_to_gt_trajectory=4.58221 if i==138 else .1)
        if 140<=i<150:
            m["collision_any"]=m["collision_rear"]=1
        for name,v in m.items():
            yield dict(name=name,values=v,rollout_id="test",timestamps_us=T0+i*100000,
                    valid=True,invalid_is_unknown=False)

def summary():
    return dict(n_failed_rollouts=0,rollouts=[dict(rollout_id="test",score=1.,score_metrics=dict(
        progress_clipped_rel=P,gt_dist_traveled_m=G,progress_score=1,
        collision_at_fault=0,offroad=0,left_corridor_laterally=0))])

def dataset():
    t=T0+100000*np.arange(N+1)
    def line(s):
        return np.stack([s,np.zeros_like(s),np.zeros_like(s)],axis=-1)
    def q(shape):
        x=np.zeros(shape+(4,))
        x[...,3]=1
        return x
    pos=line((t-T0)*1.e-5)
    grid=t[:-1,None]+100000*np.arange(65)
    plan=line((grid-T0)*1.e-5)
    return dict(t_us=t,origin_us=t[:-1],grid_us=grid,
         rig=pos,rig_q=q((N+1,)),box=pos,box_q=q((N+1,)),gt=pos,
         gt_q=q((N+1,)),gt_line=pos,a=plan,a_q=q((N,65)),
         plans=np.repeat(plan[:,None],6,axis=1),a_idx=np.zeros(N,int))

class FakeActors:
    def get_polygons_at_time(self,t):
        box=NS(intersects=lambda other: 140<=(t-T0)//100000<150)
        return NS(get_idx_for_agent=lambda k:0,
                  get_front_bumper_line_for_agent=lambda k:"front",
                  get_rear_bumper_line_for_agent=lambda k:"rear",
                  boxes=[box,NS(footprint=NS(intersects=lambda side:side=="rear"))],
                  agent_ids=["EGO","OTHER"])

def synthetic_reader(files,asset,out):
    table(out/"camera-times.csv", [{"camera_id":"a","start_us":T0,"end_us":T0+30000}])
    qc=dict(decisions=N,k=6,h=64,unique_matches=N,cameras=6,calibration_count=6,camera_frames=1200,
        controls=199,actors=1,alignment_ok=True,camera_checks=True,solver_failure_steps=0,
        same_decision_grid=True,gt_present=True)
    return dataset(),qc,NS(actor_polygons=FakeActors()),None,[dict(id="OTHER",label="test",static=False)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
        self.run=self.d/"native"
        self.root=self.d/"usdzs"
        self.run.mkdir()
        self.man=self.run/"scene-manifest.yaml"
        self.man.write_text("scenes:\n- source:\n    usdz_uuid: "+UID+"\n")
        self.src=self.d/(UID+".usdz")
        fake_usdz(self.src)

    def test_cache_hit_without_refetch(self):
        res=cache.ensure(self.man,self.root,self.src)
        self.assertEqual(res["origin"],"LOCAL_IMPORT")
        with patch("subprocess.run",side_effect=AssertionError("Cache hit called downloader")):
            r=cache.ensure(self.man,self.root,fetch=self.src)
        self.assertEqual(r["origin"],"HIT")
        self.assertEqual(r["sha256"],digest(self.src))

    def test_subdir_and_alias(self):
        path=self.root/"releases"/self.src.name
        path.parent.mkdir(parents=True)
        fake_usdz(path)
        self.assertEqual(cache.ensure(self.man,self.root)["path"],str(path))

    def test_partial_failed_fetch_not_published(self):
        sh=self.d/"bad"
        sh.write_text('#!/bin/sh\nprintf bad > "$2"\nexit 0\n')
        sh.chmod(0o700)
        with self.assertRaises(zipfile.BadZipFile):
            cache.ensure(self.man,self.root,fetch=sh)
        self.assertFalse((self.root/self.src.name).exists())

    def test_helper_once(self):
        p=self.d/"local_copy.sh"
        p.write_text('#!/bin/sh\nset -eu\ncp "'+str(self.src)+'" "$2"\n')
        p.chmod(0o700)
        a=cache.ensure(self.man,self.root,fetch=p)
        self.assertEqual(a["origin"],"FETCH")
        p.unlink()
        self.assertEqual(cache.ensure(self.man,self.root,fetch=p)["origin"],"HIT")

    def test_wrong_hash_never_replaces(self):
        cache.ensure(self.man,self.root,self.src)
        with self.assertRaisesRegex(ValueError,"checksum"):
            cache.ensure(self.man,self.root,self.src,expected="0"*64)
        self.assertEqual(digest(self.root/self.src.name),digest(self.src))

    def test_invalid_cached_file_preserved(self):
        self.root.mkdir()
        p=self.root/self.src.name
        p.write_bytes(b"partial")
        with self.assertRaises(zipfile.BadZipFile):
            cache.ensure(self.man,self.root,self.src)
        self.assertEqual(p.read_bytes(),b"partial")

    def test_multiplicity_refused(self):
        self.man.write_text("scenes: [{},{}]")
        with self.assertRaises(ValueError):
            cache.ensure(self.man,self.root,self.src)

    def test_scored_cutoff_vs_full_window(self):
        r,f=score.evaluate_official(sample_rows(),summary(),CONF,N)
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["official_end_s"],13.8)
        self.assertEqual(r["score_frames"],139)
        self.assertEqual(r["in_score"]["collision_any"]["any"],0)
        u=r["after_handover"]["collision_any"]
        self.assertEqual((u["episodes"],u["sampled_points"],u["first_s"]),(1,10,14.))
        self.assertEqual(len(f),178)

    def test_invalid_data_not_safe(self):
        for key in ["eval_relevant","offroad","collision_rear"]:
            with self.assertRaises(ValueError):
                score.evaluate_official([s for s in sample_rows() if s["name"]!=key],summary(),CONF,N)

    def test_wrong_clock_and_expected_count(self):
        r,_=score.evaluate_official([s for s in sample_rows() if s["timestamps_us"]!=T0+500000],
                                     summary(),CONF,N)
        self.assertFalse(r["checks"]["clock_10hz"])
        self.assertFalse(r["checks"]["planned_duration"])

    def test_score_changes(self):
        r=summary()
        r["rollouts"][0]["score"]=0
        j,_=score.evaluate_official(sample_rows(),r,CONF,N)
        self.assertFalse(j["checks"]["score_exact"])

    def test_gates_and_saturation(self):
        for p,want in [(-1,0),(0,0),(.4,.5),(.8,1),(1.5,1)]:
            self.assertAlmostEqual(score.score(5,p,0,0,0)[1],want)
        for h in [(1,0,0),(0,1,0),(0,0,1)]:
            self.assertEqual(score.score(4,.4,*h)[1],0)
        self.assertEqual(score.score(4.999,.4,0,0,0)[1],1)
        self.assertIsNone(score.pdms_style({})["value"])
        self.assertEqual(score.pdms_style(dict(NC=1,DAC=1,TTC=1,EP=1,Comfort=1))["value"],1)

    def test_plan_and_mask(self):
        r,z=metrics.plans(dataset())
        self.assertEqual(r["3s"]["valid"],148)
        self.assertEqual(r["6.4s"]["valid"],114)
        self.assertEqual(r["6.4s"]["minADE6_m"]["max"],0)
        self.assertIsNone(z[-1]["ADE_m_64"])
        self.assertEqual(r["continuity"]["plan_position_change_m"]["max"],0)
        self.assertEqual(r["executed_first_step"]["xy_m"]["max"],0)

    def test_motion(self):
        q,z=metrics.motion(dataset(),readj(PROT))
        self.assertAlmostEqual(q["travel_m"],177)
        self.assertAlmostEqual(q["relative_net"],1)
        self.assertLess(q["signals"]["jerk_lon_mps3"]["peak_abs"],1.e-8)
        self.assertEqual(q["hard_brake_episodes"],0)
        self.assertEqual(q["stop_s"],0)

    def test_ttc(self):
        a=np.array([[0,0],[2,0],[2,2],[0,2]])
        self.assertAlmostEqual(geometry.convex_ttc(a,a+[8,0],[-3,0],5),2.)
        self.assertEqual(geometry.convex_ttc(a,a,[0,0],5),0)
        self.assertTrue(np.isinf(geometry.convex_ttc(a,a+[8,0],[3,0],5)))
        self.assertTrue(np.isinf(geometry.convex_ttc(a,a+[8,0],[-1,0],5)))
        self.assertTrue(np.isinf(geometry.convex_ttc(a,a+[8,3],[-3,0],5)))

    def test_pet(self):
        t=np.arange(7)
        a=[0,1,1,0,0,0,0]
        self.assertEqual(geometry.pet(a,[0,0,0,0,0,1,0],t)["pet_s"],2)
        for case in (a,[0]*7,[None]*7,[0]*5+[1]*2):
            self.assertIsNone(geometry.pet(a,case,t)["pet_s"])

    def test_telemetry(self):
        x=dataset()
        trace=self.d/"tmp"
        trace.mkdir()
        with patch.dict("os.environ",{"A_TRACE_DIR":str(trace)}):
            with capture.ModelTimer() as sw:
                pass
            capture.save_prediction(T0,np.zeros((6,64,3)),np.zeros((6,64,3,3)),0,[T0]*22,
                 ["a"]*22,sw,inference_count=1)
            capture.log_step(T0,"driver_rpc",200,end_ns=50000200)
        result=telemetry.trace_summary(trace,x,[dict(camera_id="a",start_us=T0-30000,end_us=T0)])
        self.assertEqual(result["sdk_readbacks"],1)
        self.assertFalse(result["instrumented"])
        self.assertEqual(result["driver_rpc_ms"]["p50"],50)

    def test_capture_readback_unknown(self):
        x=dataset()
        with patch.dict("os.environ",{"A_TRACE_DIR":str(self.d)}):
            with capture.ModelTimer() as sw:
                pass
            capture.save_prediction(T0,np.zeros((6,64,3)),np.zeros((6,64,3,3)),0,[T0]*22,["a"]*22,
                                    sw,inference_count=1)
        with self.assertRaises(ValueError):
            telemetry.trace_summary(self.d,x,[])

    def test_synthetic_round_trip(self):
        cache.ensure(self.man,self.root,self.src)
        st=self.run/"rollouts"/"scene"/"run1"
        st.mkdir(parents=True)
        for p in (st/"rollout.asl",st/"metrics.parquet",self.run/"driver-config.yaml",self.run/"controller-config.yaml"):
            p.write_text("synthetic fixture")
        (self.run/"aggregate").mkdir()
        savej(self.run/"aggregate"/"results-summary.json",summary())
        savej(self.run/"eval-config.yaml",CONF)
        out=self.d/"output"
        status=pipeline.evaluate(self.run,self.root,out,N,PROT,hooks=dict(
                    reader=synthetic_reader,read_rows=lambda p:sample_rows()))
        self.assertEqual(status,"INCOMPLETE")
        self.assertEqual(readj(out/"summary.json")["geometry"]["contact_onsets"],1)
        self.assertFalse(readj(out/"checks.json")["fresh_launch"])
        self.assertTrue(readj(out/"checks.json")["actor_contacts_match"])
        z=self.d/"test.zip"
        pipeline.pack(out,z)
        with zipfile.ZipFile(z) as f:
            self.assertEqual(set(f.namelist()),set(pipeline.PUBLIC_FILES))
            self.assertNotIn("sources.json",f.namelist())
        with self.assertRaises(FileExistsError):
            pipeline.pack(out,z)
        (out/"LOCAL_NOTES.md").write_text("/home/example/private")
        with self.assertRaises(ValueError):
            pipeline.pack(out,self.d/"no.zip")


if __name__=="__main__":
    unittest.main()
