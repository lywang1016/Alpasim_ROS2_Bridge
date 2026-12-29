"""Spline-parameter STOMP with spatial, not temporal, costs. No ground truth scorer."""
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from time import perf_counter
import numpy as np
from scipy.interpolate import BSpline
from ..path_cost.spatial import (path_cost, margin_terms, Rejected, D_MAX, WHEELBASE,
                                K_MAX, N_FREE, M, require)


@dataclass(frozen=True)
class Config:
    rollouts: int=16
    iterations: int=8
    sigma_start: float=.42
    sigma_end: float=.075
    h: float=10.
    local: float=.35
    floor: float=1.e-10


def seed_for(scenario,step,replicate=0):
    # Stable pairing across groups, unaffected by job order.
    k=f'E01/v1/{scenario}/{int(step)}/{int(replicate)}'
    return int.from_bytes(sha256(k.encode()).digest()[:8],'little')


@lru_cache(None)
def matrices():
    # Lift 8 controls to the frozen 12 coefficients. Penalize second differences.
    lift=np.vstack([np.zeros((3,N_FREE)),np.eye(N_FREE),np.eye(N_FREE)[-1]])
    D=np.diff(lift,2,axis=0)
    cov=np.linalg.inv(D.T@D+.10*np.eye(N_FREE))
    scale=np.sqrt(np.diag(cov))
    cov=cov/np.outer(scale,scale)
    smooth=cov/(N_FREE*cov.max(axis=0))
    return lift,np.linalg.cholesky(cov),smooth


@lru_cache(1024)
def basis(n, normalized_knots=None):
    knots=np.r_[np.zeros(3),np.linspace(0,1,10),np.ones(3)]
    if normalized_knots is not None:
        knots=np.asarray(normalized_knots)
    b=BSpline(knots,matrices()[0],3)(np.arange(1,n+1)/n)
    return b/np.maximum(1e-15,b.sum(axis=0))


def spatial_cost(p,static,road,score,*,normalized_knots=None):
    # Decompose the frozen A into spatial densities with mean exactly A.
    # Share peak loss across tied maxima and terminal regularization at the end.
    n=len(p.u)-1
    loss=np.zeros(n)
    margins=[]
    for layer,saturation,weight in ((static,10.,8.),(road,2.,4.)):
        gap=layer.gap_m[1:]
        e=margin_terms(gap)
        mx=e.max()
        mask=e==mx
        loss += .5*weight*e
        loss[mask] += .5*weight*mx*n/mask.sum()
        x=np.clip((gap-M)/(saturation-M),0.,1.)
        margins.append(x*(2.-x))
    loss+=1.-np.minimum(*margins)
    d2=(p.offset[1:]/D_MAX)**2
    loss+=.5*d2
    loss[-1]+=.5*n*d2[-1]
    loss+=.1*(p.kappa[1:]/K_MAX)**2
    loss+=.2*(WHEELBASE*np.diff(p.kappa)/(K_MAX*np.diff(p.s)))**2
    if not np.isclose(loss.mean(),score['A'],rtol=1e-10,atol=1e-12):
        raise RuntimeError('spatial cost diverges from frozen A')
    a=basis(n,normalized_knots).T@loss
    return score['tier']+a/(1.+a)


@dataclass
class Trial:
    c: np.ndarray
    path: object
    score: dict
    local: np.ndarray
    layers: tuple

    @property
    def J(self):
        return self.score['J']


@dataclass
class Result:
    zero: Trial
    best: Trial
    trace: list
    errors: dict
    evaluations: int
    elapsed_s: float
    seed: int


def probabilities(cost,h):
    table=np.asarray(cost,dtype=float)
    delta=table.max(axis=0)-table.min(axis=0)
    scaled=(table-table.min(axis=0))/np.where(delta>1e-12,delta,1.)
    w=np.exp(-h*scaled)
    return w/w.sum(axis=0)


def optimize(parent,scene,seed,config=Config()):
    """scene(path) must requery both raw and continuous geometry for each trial."""
    require(config.rollouts>=2 and config.rollouts%2==0 and config.iterations>=1 and
            0<config.sigma_end<=config.sigma_start and 0<=config.local<=1 and
            config.h>0 and config.floor>=0,'bad search configuration')
    start=perf_counter()
    rng=np.random.Generator(np.random.PCG64(seed))
    _,noise_factor,smooth=matrices()
    errors=Counter()
    trace=[]
    count=0
    def evaluate(c):
        nonlocal count
        count+=1
        path=parent.trial(c)
        obs,road=scene(path)
        score=path_cost(path,obs,road)
        local=spatial_cost(path,obs,road,score)
        return Trial(c.copy(),path,score,local,(obs,road))

    def attempt(c):
        try:
            return evaluate(c)
        except Rejected as e:
            errors[str(e)]+=1
            return None

    # Fail explicitly on an unassessable parent. A valid but risky parent is allowed.
    zero=best=evaluate(np.zeros(N_FREE))
    for idx,sigma in enumerate(np.geomspace(config.sigma_start,config.sigma_end,config.iterations)):
        old=best
        prior_errors = errors.copy()
        eps=(rng.standard_normal((config.rollouts//2,N_FREE))@noise_factor.T)*sigma
        # Project and weight the actual perturbations. Rejected trials carry no mass.
        pool=[old]
        for c in np.clip(old.c+np.vstack((eps,-eps)),-D_MAX,D_MAX):
            trial=attempt(c)
            if trial is not None:
                pool.append(trial)
        js=np.array([r.J for r in pool])
        mixed=(1-config.local)*js[:,None]+config.local*np.vstack([r.local for r in pool])
        prob=probabilities(mixed,config.h)
        delta=smooth@np.sum(prob*(np.array([r.c for r in pool])-old.c),axis=0)
        step=None
        if np.linalg.norm(delta)>1e-12:
            step=attempt(np.clip(old.c+delta,-D_MAX,D_MAX))
        # Monotone acceptance. Prefer the weighted STOMP proposal when improving.
        source='hold'
        if step is not None and step.J<old.J-config.floor:
            best=step
            source='weighted'
        elif js.min()<old.J-config.floor:
            best=pool[int(np.argmin(js))]
            source='sample'
        trace.append(dict(iteration=idx,sigma_m=float(sigma),accepted=source,valid=len(pool)-1,
                          old=old.J,best_sample=float(js.min()),proposal=None if step is None else step.J,
                          J=best.J,tier=best.score['tier'],controls=best.c.tolist(),
                          rejected=dict(errors-prior_errors),delta=delta.tolist(),
                          sample_controls=pool[int(np.argmin(js))].c.tolist(),
                          proposed_controls=None if step is None else step.c.tolist()))
    return Result(zero,best,trace,dict(errors),count,perf_counter()-start,int(seed))
