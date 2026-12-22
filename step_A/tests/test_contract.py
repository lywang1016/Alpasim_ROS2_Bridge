"""Synthetic E4-like marginal counts to test the comparison and rejection paths."""
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from a_pilot import pipeline,regression,score,metrics,cache,supplement,telemetry,native,capture
from a_pilot.common import savej,table,readj
from test_pilot import dataset, sample_rows, summary, CONF, PROT, N, T0, fake_usdz, UID


class Contract(TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.folder=Path(self.d.name)

    def test_regression_and_rejection(self):
        root=self.folder
        data=dataset()
        ids=np.repeat(np.arange(6),[24,32,29,32,30,30])
        ids[83],ids[130]=ids[130],ids[83]
        np.savez(root/"aligned.npz",a_idx=ids,plans=data["plans"],a=data["a"],t_us=data["t_us"])
        table(root/"decisions.csv",[dict(i=i) for i in range(N)])
        s,rows=score.evaluate_official(sample_rows(),summary(),CONF,N)
        q,_=metrics.plans(data)
        qc=dict(controls=199,actors=56,camera_frames=1200,cameras=6,calibration_count=6,unique_matches=N)
        savej(root/"summary.json",dict(score=s,execution=qc,plan=q))
        self.assertTrue(all(regression.e4(root).values()))
        (root/"decisions.csv").write_text("i\n0\n")
        self.assertFalse(regression.e4(root)["decision_rows"])

    def test_recorded_trajectory_derivatives(self):
        d=dataset()
        q=np.broadcast_to(d["a_q"][:,None],(N,6,65,4))
        v,a,k=native.plan_signals(d["plans"],q)
        self.assertTrue(np.allclose(v,10))
        self.assertLess(np.max(abs(a)),1e-8)
        self.assertLess(np.max(abs(k)),1e-8)

    def test_default_pdms_unknown_and_verified_optional_scores(self):
        p=readj(PROT)
        x=dataset()
        _,rows=score.evaluate_official(sample_rows(),summary(),CONF,N)
        _,tr=metrics.motion(x,p)
        g=dict(ttc_valid_s=17.6,shape_adaptation_needed=[],ttc_low_episodes=0)
        result=supplement.summarize({},rows,tr,g,p)
        self.assertIsNone(result["pdms_style_local"]["value"])
        self.assertIsNone(result["speeding_share"])
        p["comfort_bounds"]={k:[-1,1] for k in ["a_lon_mps2","a_lat_mps2","jerk_lon_mps3",
                       "jerk_lat_mps3","yaw_rate_radps","yaw_acc_radps2"]}
        ann=dict(frames=[dict(t_us=v["ts"],drivable_margin_m=1,speed_limit_mps=9,
                              route_s_m=i,legal_reference_s_m=i) for i,v in enumerate(rows)])
        self.assertAlmostEqual(supplement.summarize(ann,rows,tr,g,p)["pdms_style_local"]["value"],1)
        self.assertAlmostEqual(supplement.summarize(ann,rows,tr,g,p)["speeding_share"],1)

    def test_model_capture_clock_and_full_readback(self):
        x=dataset()
        t=x["origin_us"][:1]
        wire=np.zeros((1,6,64,3))
        selected=dict(origin_us=t,a_idx=[0],wire_rig=wire)
        with patch.dict(os.environ,{"A_TRACE_DIR":str(self.folder)}):
            class T:
                ms=35.
                gpu_ms=30.
                peak_bytes=2**30
            capture.save_prediction(T0,wire[0],np.zeros((6,64,3,3)),0,[T0]*22,
                                     ["cam"]*22,T,inference_count=1)
            for k in ("driver_rpc","driver_service","controller_rpc"):
                capture.log_step(T0,k,100,end_ns=10000100)
        cameras=[dict(camera_id="cam",start_us=T0,end_us=T0)]
        self.assertTrue(telemetry.trace_summary(self.folder,selected,cameras)["instrumented"])
        selected["wire_rig"]=wire+1
        with self.assertRaises(ValueError):
            telemetry.trace_summary(self.folder,selected,cameras)

    def test_single_launch_with_local_fixture_only(self):
        f=self.folder
        manifest=f/"scene-manifest.yaml"
        manifest.write_text("scenes:\n- source:\n    usdz_uuid: "+UID+"\n")
        src=f/(UID+".usdz")
        fake_usdz(src)
        c=f/"usdzs"
        cache.ensure(manifest,c,source=src)
        fake=f/"local_stub.sh"
        fake.write_text("""#!/bin/sh
set -eu
test "$A_TRACE_DIR" = "$4"
test -s "$2"
mkdir -p "$3/rollouts/clip/pilot" "$3/aggregate"
cp "$1" "$3/scene-manifest.yaml"
for i in rollouts/clip/pilot/rollout.asl rollouts/clip/pilot/metrics.parquet aggregate/results-summary.json controller-config.yaml driver-config.yaml eval-config.yaml
do printf synthetic > "$3/$i"
done
""")
        fake.chmod(0o700)
        run,side=pipeline.launch(manifest,c,fake,f/"new",177,f)
        self.assertTrue((run/"scene-manifest.yaml").is_file())
        self.assertEqual(readj(run.parent/"launch.json")["exit_code"],0)
        self.assertTrue(side.is_dir())
        with self.assertRaises(FileExistsError):
            pipeline.launch(manifest,c,fake,f/"new",177,f)

    def test_unverified_assumptions_fail(self):
        with self.assertRaisesRegex(ValueError,"version mismatch"):
            score.evaluate_official(sample_rows(),summary(),
                dict(CONF,aggregation_modifiers={"max_dist_to_gt_trajectory":5}),N)
        record=summary()
        record["rollouts"][0]["score"]=None
        with self.assertRaises(ValueError):
            score.evaluate_official(sample_rows(),record,CONF,N)
        with self.assertRaises(ValueError):
            score.evaluate_official(sample_rows(),dict(summary(),n_failed_rollouts=1),CONF,N)
