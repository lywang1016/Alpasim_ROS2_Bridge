"""Join the native post-propagation CSV to request intervals. No feedback to control."""
import csv
from pathlib import Path

import numpy as np
from .common import one, require, table
from .metrics import stats

SIGNALS=("u_steering_angle","u_longitudinal_actuation","front_steering_angle","acceleration")


def attach(run, controls, decisions):
    path=Path(run)/"controller"
    found=list(path.glob("alpasim_controller_*.csv"))
    if not found:
        return {"command_rows":0}
    with one(found,"controller CSV").open() as f:
        raw=list(csv.DictReader(f))
    require(len(raw)==len(controls),"Controller CSV length differs from ASL")
    warm=len(controls)-len(decisions)
    require(warm>=0 and np.array_equal([x["state_us"] for x in controls[warm:]],decisions),
            "Forced prefix or controller grid differs")
    for i,(row,cmd) in enumerate(zip(controls,raw)):
        require(row["future_us"]==int(cmd["timestamp_us"]) and
                row["future_us"]-row["state_us"]==100000 and
                (i==0 or row["state_us"]==controls[i-1]["future_us"]),"Control time mismatch")
        row["phase"]="forced" if i<warm else "driven"
        for key in SIGNALS:
            row[key]=float(cmd[key])
            require(np.isfinite(row[key]),"Nonfinite control")
    return dict(command_rows=len(controls),forced_prefix=warm,driven=len(decisions),
                solve_count=sum(z["solve_count"] for z in controls),
                failed_solves=sum(z["failed_solve_count"] for z in controls),
                driven_commands={k:stats([r[k] for r in controls[warm:]]) for k in SIGNALS})


def contact_intervals(out,events,t0):
    with (out/"controls.csv").open() as f:
        controls={int(r["future_us"]):r for r in csv.DictReader(f)}
    results=[]
    for e in events:
        t=t0+int(round(e["t_s"]*1e6))
        before=controls.get(t-100000)
        approaching=controls.get(t)
        results.append(dict(contact_s=e["t_s"],object_direction=e["object_direction"],
            label=e["label"],static=e["static"],relative_mps=e["relative_mps"],
            radial_closing_mps=e["radial_closing_mps"],
            ego_last_interval_mps=e["ego_last_interval_mps"],
            other_last_interval_mps=e["other_last_interval_mps"],
            **{prefix+k:float(row[k]) for prefix,row in [("pre_",before),("impact_interval_",approaching)]
               if row and row["phase"]=="driven" for k in SIGNALS}))
    return results
