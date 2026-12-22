"""Read back the original E4 archive only. Never use as an expectation for a fresh rollout."""
import csv
from pathlib import Path
import numpy as np
from .common import readj,require


def e4(out):
    out=Path(out)
    result=readj(out/"summary.json")
    s=result["score"]
    qc=result["execution"]
    plan=result["plan"]
    with (out/"decisions.csv").open(encoding="utf-8") as f:
        q=list(csv.DictReader(f))
    with np.load(out/"aligned.npz",allow_pickle=False) as aligned:
        ids=aligned["a_idx"]
        k=aligned["plans"]
        checks=dict(shape=k.shape==(177,6,65,3),a_matches=(len(ids)==177 and np.all((ids>=0)&(ids<6))
                and np.allclose(k[np.arange(177),ids],aligned["a"],atol=.0001,rtol=0)),
                d83=int(ids[83])==4 if len(ids)>83 else False,
                index_counts=np.array_equal([np.sum(ids==i) for i in range(6)],[24,32,29,32,30,30]),
                clock=np.all(np.diff(aligned["t_us"])==100000))
    checks.update(decision_rows=len(q)==qc["unique_matches"]==177,
         controls=qc["controls"]==199,actors=qc["actors"]==56,camera_frames=qc["camera_frames"]==1200,
         cameras=qc["cameras"]==qc["calibration_count"]==6,
         score=s["official_U"]==1 and s["checks"]["score_exact"],
         score_window=s["score_frames"]==139 and abs(s["official_end_s"]-13.8)<1e-7,
         full_time=abs(s["recorded_end_s"]-17.7)<1e-7,
         contact_outside_score=s["in_score"]["collision_any"]["any"]==0,
         rear_contact=s["after_handover"]["collision_rear"]["first_s"]==14.0,
         contact_points=s["after_handover"]["collision_any"]["sampled_points"]==10,
         physical_progress=abs(s["native_components"]["progress_clipped_rel"]-1.2779786604)<1e-7,
         short_window=plan["3s"]["valid"]==148,long_window=plan["6.4s"]["valid"]==114)
    return {k:bool(v) for k,v in checks.items()}
