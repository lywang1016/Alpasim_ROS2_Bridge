"""Invoke after the D session's current committed frame, exactly once."""
from step_E.online_de03.entry import Selected


def select_d(session, current, xyz, rot, edge, v, delta, a0, route):
    choice = session.choose(current, xyz, rot, edge, v, delta, a0, route)
    b = choice.decision
    future = b.forecast.snapshot
    if (choice.step != session.clock.index(current.t_us) or
            choice.intended != (b.winner if session.clock.issue_control(current.t_us) else None)
            or b.forecast.frames_available != 21 or not b.query["known"]):
        raise ValueError("D causal selection inconsistent")
    return Selected("D",session.scope,session.clock,current.t_us,future,b.winner,b.scores,
                    b.progress,b.query,xyz,rot,edge,(v,delta,a0),route,b.forecast)
