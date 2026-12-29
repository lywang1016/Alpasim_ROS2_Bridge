"""B/C controls issue the chosen SDK plan directly, also for all-infeasible sets."""
from types import SimpleNamespace
import numpy as np
from step_E.st_e02.planner import plan_hash


def selected_plan(sel):
    if sel.terminal:
        raise ValueError("terminal proposal")
    k = sel.winner
    pos, rot = sel.xyz[k], sel.rot[k]
    ds = np.linalg.norm(np.diff(pos[:, :2], axis=0, prepend=np.zeros((1, 2))), axis=1)
    traces = sel.scores.dynamics.traces
    vectors = dict(x=pos, r=rot, s=ds.cumsum(), v=traces["v_mid"][k], a=traces["ax"][k])
    return SimpleNamespace(method="P", vectors=vectors,
                           output=dict(plan_hash=plan_hash(sel.future.times, pos, rot)))
