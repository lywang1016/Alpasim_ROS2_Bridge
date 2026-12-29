"""Adapters between live B02/C02 selectors and a single shared refinement."""
from dataclasses import dataclass
from .live_input import make_feed, optimize_current
from .reference import for_policy


@dataclass(frozen=True)
class Selected:
    group: str
    scope: object
    clock: object
    t0: int
    future: object
    winner: int
    scores: object
    progress: object
    query: dict
    xyz: object
    rot: object
    edge: int
    state: tuple
    route: object
    forecast: object = None

    @property
    def terminal(self):
        return not self.clock.issue_control(self.t0)

    def feed(self):
        return make_feed(group=self.group,scope=self.scope,t0=self.t0,
                         snapshot=self.future,winner=self.winner,xyz=self.xyz,rot=self.rot,
                         route=self.route,state=self.state,
                         history_count=self.forecast.frames_available if self.group=="D" else None,
                         observed_through_us=self.forecast.snapshot.current.t_us if self.group=="D" else None)

    def optimize(self, static, solve_r27):
        """solve_r27(feed, static) must bind the fresh R2.7 invocation and log its evidence."""
        z = self.feed()
        return optimize_current(z,static,lambda:solve_r27(z,static),scores=self.scores,clock=self.clock)

    def policy_plan(self, decision, samples, original, est):
        if self.terminal:
            raise ValueError("no action on terminal diagnostic")
        return for_policy(decision,t0=self.t0,times=self.future.times,parent_idx=self.winner,
                          edge_idx=self.edge,samples=samples,original=original,estimated_pose=est)


def select_e(env,current,xyz,rot,edge,v,delta,a0,route):
    future = env.world.snapshot(current)
    winner,scores,prog,query = env.choose(future,xyz,rot,edge,v,delta,a0,route)
    if not query["known"]:
        raise ValueError("E selection cannot score unknown geometry")
    return Selected("E",env.scope,env.clock,current.t_us,future,winner,scores,prog,query,
                    xyz,rot,edge,(v,delta,a0),route)
