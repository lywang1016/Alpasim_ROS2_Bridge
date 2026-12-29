"""Post-run consistency checks. Does not certify that a simulation took place."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

import os
ROOT=Path(os.environ["KIT"])
FIELDS = """group run session step t0_us asset_sha actual_seed future_end_us input_end_us
terminal issued edge_idx parent_idx first_r road_ok t0_gap_m stomp_calls st_calls
branch p_ok p_s p_q p_hash option_method option_s option_q option_hash
out_method out_hash out_F n_request n_mpc ref_first_us ref_last_us
max_pos_m max_rot_rad next_t_us optimizer_ms""".split()
EMPTY_AT_END = FIELDS[FIELDS.index("first_r"):FIELDS.index("stomp_calls")] + FIELDS[FIELDS.index("branch"):]
def read(path):
    with Path(path).open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def require(x, msg):
    if not x:
        raise ValueError(msg)

def as_num(x):
    a=float(x)
    require(math.isfinite(a),"nonfinite number")
    return a

def digest(x):
    require(re.fullmatch("[a-f0-9]{64}",x) is not None, "invalid plan hash")
    return x

def check(data, only=None):
    scenes = {r["run"]:r for r in read(ROOT/"protocol/scenes.csv") if r["run"] in ("S5","S4","S2")}
    expected = {(g,r) for g in "BCDE" for r in scenes}
    if only:
        key = tuple(only.split("-"))
        require(key in expected, "unknown case")
        expected={key}
    past = {r["session"] for r in read(ROOT/"reference/ABC_outcomes.csv")}
    expected_keys = {(g,r,i) for g,r in expected for i in range(int(scenes[r]["nodes"]))}
    seen, session, counts = set(), {}, Counter()
    for line,row in enumerate(data, 2):
        try:
            require(set(FIELDS) <= set(row) and all(row[k] is not None for k in FIELDS), "incomplete columns")
            g,r,u=row["group"],row["run"],row["session"]
            k=(g,r)
            i=int(row["step"])
            require(k in expected and (g,r,i) in expected_keys and (g,r,i) not in seen,"wrong or duplicate step")
            seen.add((g,r,i))
            require(u.strip() and u not in past and session.setdefault(k,u)==u,"invalid session")
            a=scenes[r]
            t=int(a["first"])+100000*i
            end=t==int(a["last"])
            require(int(row["t0_us"])==t and int(row["future_end_us"])==t+6400000<=int(a["source_last"]),"clock")
            require(int(row["input_end_us"])==(t if g in ("B","D") else t+6400000),"future source")
            require(row["asset_sha"]==a["asset_sha"] and row["actual_seed"]==a["actual_seed"],"seed or scene")
            require(int(row["terminal"])==int(end) and int(row["issued"])==int(not end),"issue count")
            require(all(int(row[v]) in range(6) for v in ("edge_idx","parent_idx")),"proposal index")
            counts[g+"_nodes"]+=1
            n=int(row["feasible"])
            pure=g in ("B","C")
            repair=not pure and n==0 and not end
            require(0<=n<=6 and int(row["all_infeasible"])==int(n==0) and int(row["repair_only"])==repair,"repair flag")
            if end:
                require(int(row["stomp_calls"])==int(row["st_calls"])==0 and
                        all(row[f] in ("","NA") for f in EMPTY_AT_END),"unexpected terminal results or action")
                continue
            if pure:
                require(row["branch"]=="PURE" and int(row["stomp_calls"])==int(row["st_calls"])==0
                    and row["out_method"]=="P" and int(row["out_F"])==int(n>0)
                    and row["option_method"]=="NONE" and int(row["plans_checked"])==0,"pure branch")
                on=False
                p_hash=digest(row["p_hash"])
                require(row["out_hash"]==p_hash and as_num(row["optimizer_ms"])==0, "pure delivery")
                as_num(row["p_s"])
                as_num(row["p_q"])
            else:
                tick, road = int(row["first_r"]),int(row["road_ok"])
                require(0<=tick<=64 and road in (0,1),"road flag")
                on=repair or tick>0 or as_num(row["t0_gap_m"])<=0 or not road
                require(int(row["stomp_calls"])==int(on) and int(row["plans_checked"])>0 and
                    (int(row["st_calls"])==1 or (int(row["st_calls"])==0 and row["option_method"]=="NONE"
                     and row["fit_rejected"]=="1")),"optimizer count")
                require(row["branch"]==("T" if on else "ZT"),"branch")
                p=(as_num(row["p_s"]),as_num(row["p_q"]))
                eligible=int(row["p_ok"])
                require(eligible in (0,1) and not (repair and eligible),"eligibility")
                p_hash=digest(row["p_hash"])
                opt=row["option_method"]
                require(opt in (("G" if on else "Z0"),"SEARCH","NONE"),"option")
                if opt=="NONE":
                    require(eligible and all(row["option_"+v] in ("","NA") for v in ["s","q","hash"]),"missing valid output")
                    keep=True
                else:
                    cand=(as_num(row["option_s"]),as_num(row["option_q"]))
                    digest(row["option_hash"])
                    keep=bool(eligible and p>=cand)
                require(row["out_method"]==("P" if keep else opt) and int(row["out_F"])==1,"acceptance")
                require(row["out_hash"]==(p_hash if keep else row["option_hash"]),"wrong output")
            require(int(row["ref_first_us"])==t and int(row["ref_last_us"])==t+6400000 and
                    int(row["n_request"])==int(row["n_mpc"])==65,"incomplete reference")
            require(0<=as_num(row["max_pos_m"])<.001 and 0<=as_num(row["max_rot_rad"])<.001,"reference mismatch")
            require(int(row["next_t_us"])==t+100000 and as_num(row["optimizer_ms"])>=0,"response clock or time")
            counts[g+"_issued"]+=1
            counts[g+"_stomp"]+=int(on)
            counts[g+"_changed"]+=int(row["out_hash"]!=p_hash)
            counts[g+"_"+row["out_method"]]+=1
        except (ValueError,TypeError,KeyError) as exc:
            raise ValueError(f"CSV line {line} {exc}") from exc
    require(seen==expected_keys, f"missing nodes {len(expected_keys-seen)}")
    require(len(set(session.values()))==len(expected),"session reused")
    return dict(scope=only or "DE05",sessions=len(session),table_complete=True,counts=dict(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--only",help="one session CSV, e.g. E-S2")
    args=parser.parse_args()
    print(json.dumps(check(read(args.csv),args.only),sort_keys=True))
