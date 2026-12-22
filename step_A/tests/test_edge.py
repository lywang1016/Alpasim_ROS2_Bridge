"""A-only regression for real schema details and failure modes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import os

import numpy as np
from a_pilot import capture,controls,geometry,native,telemetry
from a_pilot.common import table


class EdgeChecks(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)

    def test_measured_selection_is_required_for_duplicates(self):
        self.assertEqual(native.resolve_index([2,4],None),-1)
        self.assertEqual(native.resolve_index([2,4],4),4)
        self.assertEqual(native.resolve_index([1],None),1)
        with self.assertRaises(ValueError):
            native.resolve_index([0,3],4)

    def test_camera_uses_completed_exposure(self):
        t=4000000
        ends=[t-2000000,t-1000000,t-500000,t-100000,t-2000,t+1]
        import collections
        cameras=collections.defaultdict(lambda:ends)
        pairs=telemetry.expected_images(t,cameras)
        self.assertEqual(len(pairs),22)
        self.assertEqual([v for k,v in pairs if k=="camera_front_wide_120fov"],ends[:-1])
        self.assertEqual(max(v for k,v in pairs),t-2000)
        with self.assertRaises(ValueError):
            telemetry.expected_images(t,collections.defaultdict(lambda:ends[1:]))

    def test_quat_sign(self):
        q=np.array([[1.,0.,0.,0.]])
        self.assertEqual(telemetry.quat_error(q,-q),0)
        self.assertAlmostEqual(telemetry.quat_error(q,q[:,::-1]),np.pi)

    def test_rpc_partial_failure_does_not_swallow_exception(self):
        with patch.dict(os.environ,{"A_TRACE_DIR":str(self.d)}):
            with self.assertRaises(TimeoutError):
                with capture.step_clock(0,"driver_rpc"):
                    raise TimeoutError()
        rec=telemetry.records(self.d,"driver_rpc")[0]
        self.assertTrue(rec["timeout"])
        self.assertEqual(rec["error"],"TimeoutError")
        self.assertGreaterEqual(rec["end_ns"],rec["start_ns"])

    def test_driver_decorator_preserves_response(self):
        reply=NS(trajectory=NS(poses=[]))
        @capture.time_driver_call
        def drive(service,request,context):
            return reply
        with patch.dict(os.environ,{"A_TRACE_DIR":str(self.d)}):
            self.assertIs(drive(None,NS(time_now_us=25),None),reply)
        self.assertTrue(telemetry.records(self.d,"driver_service")[25]["fallback"])

    def test_duplicate_sidecar_never_averaged(self):
        with patch.dict(os.environ,{"A_TRACE_DIR":str(self.d)}):
            for i in range(2):
                capture.log_step(0,"controller_rpc",1,end_ns=2)
        with self.assertRaises(ValueError):
            telemetry.records(self.d,"controller_rpc")

    def test_two_contacts_keep_independent_directions(self):
        from shapely.geometry import box,LineString
        ego,a,b=box(-1,-1,1,1),box(.8,-.5,1.1,.5),box(-1.1,-.5,-.8,.5)
        boxes=[NS(footprint=p,intersects=lambda other,p=p:p.intersects(other.footprint))
               for p in [ego,a,b]]
        at=NS(boxes=boxes,agent_ids=["EGO","a","b"],get_idx_for_agent=lambda k:0,
            get_front_bumper_line_for_agent=lambda k:LineString([(1,-1),(1,1)]),
            get_rear_bumper_line_for_agent=lambda k:LineString([(-1,-1),(-1,1)]))
        sim=NS(actor_polygons=NS(get_polygons_at_time=lambda t:at))
        rows=[dict(t_s=t/10,ts=t*100000,collision_front=True,collision_rear=True,
                   collision_any=True,collision_lateral=False) for t in (0,1)]
        stats,_,events,_=geometry.measure(sim,rows,[],dict(ttc_cap_s=5,low_ttc_s=1.5))
        self.assertEqual(stats["direction_mismatches"],0)
        self.assertEqual([r["object_direction"] for r in events],["front","rear"])
        self.assertEqual(stats["maximum_concurrent_contacts"],2)

    def test_commands_match_response_clock(self):
        (self.d/"controller").mkdir()
        signals={k:.2 for k in controls.SIGNALS}
        table(self.d/"controller/alpasim_controller_test.csv",
              [dict(timestamp_us=t,**signals) for t in (100000,200000)])
        rows=[dict(state_us=t,future_us=t+100000,solve_count=1,failed_solve_count=0)
              for t in (0,100000)]
        self.assertEqual(controls.attach(self.d,rows,[100000])["forced_prefix"],1)
        self.assertEqual(rows[1]["phase"],"driven")
        rows[1]["future_us"]+=1
        with self.assertRaises(ValueError):
            controls.attach(self.d,rows,[100000])
