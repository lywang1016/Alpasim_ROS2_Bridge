"""Score complete fixed-path schedules and make one deterministic selection."""

import hashlib
import time

import dynamics
import numpy as np
import progress_score
import scoring

from step_C.online_c02.navigation import route_progress

from .geometry import (
    Axis,
    World,
    angles,
    legal_prefix,
    original,
    road_profile,
    space_time,
)
from .search import CONFIG, beam, propagate, shortlist, smooth_profiles


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes())
    return h.hexdigest()


def plan_hash(t, x, r):
    return digest(t.astype("<i8"), x.astype("<f8"), r.astype("<f8"))


def rank(p):
    return (p["S"], p["Q"])


def best(seq):
    return max(seq, key=rank, default=None)


def ms(t):
    return (time.perf_counter() - t) * 1000


def first(x):
    return int(x.argmax()) + 1 if x.any() else 0


def final(p, t):
    if t and (not p["eligible"] or rank(t) > rank(p)):
        return dict(
            t,
            source="T",
            reason="P_" + p["reject"] if not p["eligible"] else "T_strictly_better",
        )
    if p["eligible"]:
        return dict(
            p,
            source="P",
            reason="no_T" if not t else "P_tie" if rank(t) == rank(p) else "P_better",
        )
    return None


class Planner:
    def __init__(self, z, static):
        t = time.perf_counter()
        self.z = z
        self.w = World(z, *static)
        self.ctx = route_progress(
            z["route"], self.w.off, z["xyz"] + z["rot"] @ self.w.off
        )
        self.route = z["route"][np.isfinite(z["route"]).all(1), :2]
        self.initial = dynamics.Initial(*z["state"])
        self.times = dict(world=ms(t))
        self.results = {}
        self.arrays = {}
        self.tree = {}
        self.diagnostics = {}
        self.pool = []
        self.p_raw = True

    def evaluate(self, key, profile, axis=None, commands=None, est=None):
        z = self.z
        if axis is None:
            x, r = (v[None] for v in original(z))
            s = np.cumsum(
                np.linalg.norm(
                    np.diff(x[:, :, :2], axis=1, prepend=np.zeros((1, 1, 2))), axis=2
                ),
                axis=1,
            )
            u = np.full_like(s, np.nan)
        elif commands is None:
            s = axis.ref[None, 1:]
            x, r, k, u = axis.pose(s, axis.at[None, 1:])
        else:
            s, v, a, ok, low, high = propagate(
                self.initial.speed, self.initial.accel, commands
            )
            ok &= s[:, -1] <= axis.L + 1e-10
            if not ok.any():
                return []
            s, v, a, commands, low, high, est = (
                val[ok] for val in (s, v, a, commands, low, high, est)
            )
            x, r, k, u = axis.pose(s)
        layer = self.w.query(x, r)
        # Include rejected finalists and proposals with unknown cells. Only
        # fully evaluated schedules have a 64-frame clearance trace.
        for name in ("obs", "road", "box_o", "box_r", "om", "rm"):
            self.tree[f"{key}_trace_{name}"] = layer[name]
        self.tree[key + "_trace_hit_c"] = layer["obs"] <= .5
        valid_r = layer["rm"] == 0
        self.tree[key + "_trace_hit_r_grid"] = valid_r & (layer["road"] <= .5)
        hit = valid_r & (layer["box_r"] <= .5)
        self.tree[key + "_trace_hit_r_geom"] = hit
        self.tree[key + "_trace_hit_r"] = hit
        cen = x + r @ self.w.off
        adv = (
            [
                progress_score.net_progress(self.route, self.w.off[:2], p[:, :2])[0]
                for p in cen
            ]
            if self.ctx.available
            else [None] * len(x)
        )
        mask = ~((layer["om"] != 0) | (layer["rm"] != 0)).any(1)
        valid = mask & np.array([not self.ctx.available or f is not None for f in adv])
        ids = np.where(valid)[0]
        if commands is not None:
            self.tree[key + "_schedules"] = commands
            self.tree[key + "_valid"] = valid
            self.tree[key + "_known"] = mask
            self.tree[key + "_est"] = est
        if not len(ids):
            return []
        sc = scoring.score(
            np.dstack((x[ids, :, :2], angles(r[ids]))),
            self.initial,
            layer["obs"][ids],
            layer["road"][ids],
            self.ctx,
            signed_o=layer["box_o"][ids], signed_r=layer["box_r"][ids],
            advances_m=[adv[i] for i in ids],
        )
        dyn = sc.dynamics
        if commands is None:
            v = dyn.traces["v_mid"]
            a = dyn.traces["ax"]
            if axis is None:
                k = dyn.traces["curvature"]
        road = legal_prefix(profile, s[:, -1]) & (layer["box_r"][:, -1] > 0)
        sequence = []
        for j, i in enumerate(ids):
            obs, edge = layer["obs"][i], layer["road"][i]
            reverse = v[i].min() < (-0.020000001 if axis is None else -1e-9)
            bounds = v[i].max() <= 45.0 + 1e-9
            raw = int(obs.min() <= 0.0)
            reject = []
            if not dyn.feasible[j]:
                reject.append("F")
            if reverse or not bounds:
                reject.append("motion")
            if not road[i]:
                reject.append("road")
            if not self.p_raw and raw:
                reject.append("introduced_raw")
            meta = dict(
                key=key,
                index=int(i),
                plan_hash=plan_hash(z["times"], x[i], r[i]),
                n_steps=64,
                known=1,
                monotone=int(not reverse),
                in_bounds=int(bounds),
                F=int(dyn.feasible[j]),
                V=dyn.violation[j],
                first_c=int(sc.first_collision_tick[j]),
                first_r=int(sc.first_road_tick[j]),
                raw_c=raw,
                safety=sc.safety[j],
                progress=sc.progress_term[j],
                comfort=dyn.comfort[j],
                Q=sc.q[j],
                S=sc.s[j],
                hit_ticks_c=int(sc.obstacle.ticks[j]), hit_ticks_r=int(sc.road.ticks[j]),
                peak_c_m=sc.obstacle.peak_m[j], peak_r_m=sc.road.peak_m[j],
                integral_c_m_sec=sc.obstacle.integral_m_sec[j],
                integral_r_m_sec=sc.road.integral_m_sec[j],
                risk_c=sc.obstacle.risk[j], risk_r=sc.road.risk[j],
                road_ok=int(road[i]),
                quality=sc.quality[j],
                advance=adv[i],
                source=key if commands is None else "SEARCH",
                eligible=int(not reject),
                reject="+".join(reject),
                reason="control",
                min_obs=obs.min(),
                min_road=edge.min(),
                min_box_r=layer["box_r"][i].min(),
                raw_tick=first(obs <= 0.0),
                end_s=s[i, -1],
                end_v=v[i, -1],
                lead_s=s[i, 14],
                v_min=v[i].min() if commands is None else low[i],
                v_max=v[i].max() if commands is None else high[i],
                wait=0.1 * np.count_nonzero(abs(v[i]) < 0.05),
                violation=",".join(a for a, b in dyn.peaks.items() if b[j] > 1 + 1e-9),
                **{"peak_" + a: b[j] for a, b in dyn.peaks.items()},
            )
            if commands is not None:
                meta.update(
                    estimate=None if np.isnan(est[i]) else est[i],
                    b_first=commands[i, 0],
                    b_second=commands[i, 1],
                )
            vec = dict(
                x=x[i],
                r=r[i],
                center=cen[i],
                s=s[i],
                u=u[i],
                k=k[i],
                v=v[i],
                a=a[i],
                b=np.full(64, np.nan) if commands is None else commands[i],
                **{a: b[i] for a, b in layer.items()},
                **{a: b[j] for a, b in dyn.traces.items()},
            )
            sequence.append((meta, vec))
        return sequence

    def save(self, mode, item):
        if item:
            self.results[mode] = item[0]
            for k, x in item[1].items():
                self.arrays[mode + "_" + k] = x
        else:
            self.results[mode] = None

    def profile(self, mode, axis):
        p = road_profile(self.w, self.z, axis)
        for tag, a in zip(("distance", "margin", "mask"), p):
            self.tree[mode + "_" + tag] = a
        return p

    def optimize(self, mode, c, near, archive=None):
        tick = time.perf_counter()
        out = {"G": "T", "Z0": "ZT"}[mode]
        axis = Axis(self.z, c, near, archive)
        info = axis.metrics
        self.diagnostics[mode] = info
        self.tree.update(
            {
                mode + "_" + f: getattr(axis, f)
                for f in ["u", "k", "s", "ref", "at", "yaw"]
            }
        )
        t = time.perf_counter()
        profile = self.profile(mode, axis)
        refs = self.evaluate(mode, profile, axis)
        if not refs:
            from step_E.path_cost import Rejected
            raise Rejected("reference outside known BEV or route support")
        ref = refs[0]
        self.save(mode, ref)
        self.times[mode + "_ref"] = ms(t)
        t = time.perf_counter()
        graph = space_time(self.w, axis)
        self.tree.update({mode + "_map_" + f: v for f, v in graph.items()})
        self.times[mode + "_graph"] = ms(t)
        info.update(
            n_stations=len(graph["st"]),
            unknown_st=int((graph["om"] != 0).sum() + 64 * (graph["rm"] != 0).sum()),
        )
        candidates = []
        incumbent = ref[0]
        for level in ("base", "strong"):
            tag = out + "_" + level
            wide = level == "strong"
            prefix = "strong_" if wide else ""
            t = time.perf_counter()
            info["st_called"] = True
            labels, st, n = beam(
                axis, graph, self.z["state"], CONFIG[prefix + "width"], wide
            )
            ids, commands = shortlist(labels, st, n, CONFIG[prefix + "finalists"])
            estimates = labels[-1, ids, 16]
            if not wide:
                more = smooth_profiles(axis, self.z["state"])
                commands = np.vstack((commands, more))
                estimates = np.r_[estimates, np.full(len(more), np.nan)]
            self.tree[tag + "_labels"] = labels
            self.tree[tag + "_counts"] = st
            self.tree[tag + "_ids"] = np.array(ids, int)
            self.times[tag + "_dp"] = ms(t)
            t = time.perf_counter()
            new = self.evaluate(tag, profile, axis, commands, estimates)
            candidates.extend(new)
            self.times[tag + "_check"] = ms(t)
            info.update(
                {
                    level + "_layers": n,
                    level + "_proposed": len(commands),
                    level + "_expanded": int(st[:, 0].sum()),
                    level + "_length": int(st[:, 3:5].sum()),
                    level + "_complete": int(st[-1, 8]),
                    level + "_rescored": len(new),
                    level + "_legal": sum(m["eligible"] for m, _ in new),
                    level + "_better": sum(
                        m["eligible"] and rank(m) > rank(incumbent) for m, _ in new
                    ),
                }
            )
            if any(
                m["eligible"] and not (m["first_c"] or m["first_r"]) for m, _ in new
            ):
                break
        self.pool.extend(m for m, _ in candidates)
        legal = [a for a in candidates if a[0]["eligible"]]

        def top(seq):
            return max(seq, key=lambda a: rank(a[0]), default=None)

        new = top(legal)
        reject = top(
            [item for item in candidates if not item[0]["eligible"]]
            + ([ref] if not incumbent["eligible"] else [])
        )
        self.save(out + "new", new)
        self.save(out + "reject", reject)
        info["first_legal"] = legal[0][0]["key"] if legal else None
        if incumbent["eligible"] and (not new or rank(incumbent) >= rank(new[0])):
            reason = (
                "no_legal_new"
                if not new
                else "reference_tie"
                if rank(incumbent) == rank(new[0])
                else "reference_better"
            )
            picked = (dict(incumbent, reason=reason), ref[1])
        elif new:
            picked = (
                dict(
                    new[0],
                    reason="reference_" + incumbent["reject"]
                    if not incumbent["eligible"]
                    else "new_better",
                ),
                new[1],
            )
        else:
            picked = None
        self.save(out, picked)
        self.times[mode + "_total"] = ms(tick)
        return picked

    def run(self, c, near, archive, main=True):
        t = time.perf_counter()
        p = self.evaluate("P", self.profile("P", None))[0]
        self.save("P", p)
        self.p_raw = p[0]["raw_c"]
        self.times["parent"] = ms(t)
        if main:
            self.optimize("Z0", np.zeros_like(c), near)
        t = self.optimize("G", c, near, archive)
        answer = final(p[0], t[0] if t else None)
        self.save(
            "OUT",
            (answer, p[1] if answer["source"] == "P" else t[1]) if answer else None,
        )
        return dict(
            progress_ok=int(self.ctx.available),
            p_ref=self.ctx.reference_m,
            results=self.results,
            metrics=self.diagnostics,
            times=self.times,
            candidates=digest(*[bytes.fromhex(m["plan_hash"]) for m in self.pool]),
        )
