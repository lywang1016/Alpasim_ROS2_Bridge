"""Build the DE04 host verifier on top of the sealed DE03 transport checks."""

import os
from pathlib import Path
import shutil


def adapt(v, edit):
    edit(
        v / "validate.py",
        [
            (
                '    mode, run = label.split("-")',
                """    from step_D.online_de04.protocol import MODE
    from readback import node, pure_choice
    group, run = label.split("-")
    mode = MODE[group]""",
            ),
            (
                'and header["mode"] == mode,',
                'and header["mode"] == mode and header["group"] == group and header["score_version"]=="S_v2",',
            ),
            ("key = dict(group=mode, run=run", "key = dict(group=group, run=run"),
            ("dict(group=mode, label=label", "dict(group=group, label=label"),
            (
                "        pilot.append(row)",
                """        extra = node(key, sel, static, stored, f, live)
        row.update(extra)
        pilot.append(row)""",
            ),
            (
                "items, elapsed, dec = recompute(",
                'items, elapsed, dec = (pure_choice if group in "BC" else recompute)(',
            ),
            (
                '                    "first_c",\n                    "first_r",',
                """                    "first_c", "first_r", "ticks_c", "ticks_r",
                    "peak_c_m", "peak_r_m", "integral_c_m_sec", "integral_r_m_sec",
                    "risk_c", "risk_r",""",
            ),
            (
                '    write(dest / "pilot.csv", pilot, fields)',
                """    fields.extend(k for k in pilot[0] if k not in fields)
    write(dest / "pilot.csv", pilot, fields)""",
            ),
            (
                'str(kit / "audit/check_pilot.py")',
                'str(Path(__file__).with_name("check_de04.py"))',
            ),
            (
                "        st = [a for a in stream[now].boxes if a.channel == 3]",
                """        if row["group"]=="B":
            record["out_hash"]=plan_hash(sel.future.times,sel.xyz[sel.winner],sel.rot[sel.winner])
            require(record["out_hash"]==row["out_hash"],"suffix affected B")
            return record
        st = [a for a in stream[now].boxes if a.channel == 3]""",
            ),
        ],
    )
    edit(
        v / "recheck.py",
        [
            (
                'and echoed["st_calls"] == 1',
                """and echoed["st_calls"] == int(search.diagnostics["S_v2"]["st_called"])
        and echoed["metrics"]["S_v2"]==search.diagnostics["S_v2"]
        and echoed["fit_fix"]==solver.fit_fix""",
            ),
            (
                'and geom["selected"] >= 0,',
                """and (geom["selected"] >= 0 or
                 str(search.diagnostics["S_v2"]["fit_rejection"]).startswith("RawReferenceSelected:")) ,""",
            ),
            ("        st_calls=1,", '        st_calls=echoed["st_calls"],'),
            (
                '    mode = "G" if geom else "Z0"\n    metrics = search.diagnostics[mode]',
                """    mode = "G" if dec.reasons else "Z0"
    if search.diagnostics["S_v2"]["fit_rejection"]:
        metrics = search.diagnostics.get(mode, {})
    else:
        metrics = search.diagnostics[mode]""",
            ),
            (
                'if k.endswith(("_schedules", "_ids", "_valid", "_counts")):',
                'if "_trace_" in k or k.endswith(("_schedules", "_ids", "_valid", "_counts", "_known")):',
            ),
            (
                '                "plan_hash",\n                "F",',
                """                "plan_hash", "hit_ticks_c","hit_ticks_r","peak_c_m","peak_r_m",
                "integral_c_m_sec","integral_r_m_sec","risk_c","risk_r",
                "F",""",
            ),
            (
                "        method=dec.method,\n        branch=dec.branch,",
                """        method=dec.method,
        fit_rejection=search.diagnostics["S_v2"]["fit_rejection"],
        fit_fix=solver.fit_fix,
        branch=dec.branch,""",
            ),
        ],
    )
    edit(
        v / "failure.py",
        [
            (
                'search["results"][branch] is None',
                'search["results"].get(branch) is None',
            ),
            (
                'gate(p["first_r"], p["road_ok"], search["gap0"])',
                'gate(p["first_r"], p["road_ok"], search["gap0"],repair=not bool(p["F"]))',
            ),
            (
                'and search["st_calls"] == 1,',
                """and search["st_calls"] == int(search["metrics"]["S_v2"]["st_called"])
        and (search["st_calls"] or search["metrics"]["S_v2"]["fit_rejection"]),""",
            ),
            (
                '    dest = P / "reviews" / label',
                """    from independent import stop_record
    stop = stop_record(stop, seq, ledger, search)
    dest = P / "reviews" / label""",
            ),
        ],
    )
    pilot = v / "check_de04.py"
    shutil.copyfile(Path(os.environ["KIT"]) / "audit/check_pilot.py", pilot)
    edit(
        pilot,
        [
            (
                "ROOT = Path(__file__).resolve().parents[1]",
                'import os\nROOT=Path(os.environ["KIT"])',
            ),
            ('for g in "DE"', 'for g in "BCDE"'),
            ('t if g=="D"', 't if g in ("B","D")'),
            (
                "            if end:",
                """            n=int(row["feasible"])
            pure=g in ("B","C")
            repair=not pure and n==0 and not end
            require(0<=n<=6 and int(row["all_infeasible"])==int(n==0) and int(row["repair_only"])==repair,"repair flag")
            if end:""",
            ),
            (
                '            tick, road = int(row["first_r"]),int(row["road_ok"])',
                """            if pure:
                require(row["branch"]=="PURE" and int(row["stomp_calls"])==int(row["st_calls"])==0
                    and row["out_method"]=="P" and int(row["out_F"])==int(n>0)
                    and row["option_method"]=="NONE" and int(row["plans_checked"])==0,"pure branch")
                on=False
                p_hash=digest(row["p_hash"])
                require(row["out_hash"]==p_hash and as_num(row["optimizer_ms"])==0, "pure delivery")
                as_num(row["p_s"])
                as_num(row["p_q"])
            else:
                tick, road = int(row["first_r"]),int(row["road_ok"])""",
            ),
        ],
    )
    s = pilot.read_text()
    a = s.index("            require(0<=tick")
    b = s.index('            require(int(row["ref_first_us"])', a)
    s = s[:a] + "".join("    " + line for line in s[a:b].splitlines(True)) + s[b:]
    pilot.write_text(s)
    edit(
        pilot,
        [
            ("on=tick>0 or", "on=repair or tick>0 or"),
            (
                'and int(row["st_calls"])==1,"optimizer count"',
                '''and int(row["plans_checked"])>0 and
                    (int(row["st_calls"])==1 or (int(row["st_calls"])==0 and row["option_method"]=="NONE"
                     and row["fit_rejected"]=="1")),"optimizer count"''',
            ),
            (
                'require(eligible in (0,1),"eligibility")',
                'require(eligible in (0,1) and not (repair and eligible),"eligibility")',
            ),
        ],
    )

    # The DE04 controls have their own live logs. Never pair with B02 or C02.
    path = v / "diagnostics.py"
    value = path.read_text()
    for begin, end in [
        ("    def old(name):", "    pilot = rows"),
        ("    prior = executed(ref,", "    cases = []"),
    ]:
        a, b = value.index(begin), value.index(end)
        value = value[:a] + value[b:]
    path.write_text(value)
    edit(
        path,
        [
            (
                '    root = P if label[0] in "ED" else Path(os.environ[label[0] + "P"])',
                "    root = P",
            ),
            (
                "        pilot,\n        job if end",
                '        pilot if group in "ED" else None,\n        job if end',
            ),
            (
                "    cases = []",
                """    require(len(actual)==len(pilot)==gate["nodes"],"support")
    write(home/"road.csv", actual)
    save(home/"segments.json", episodes(label,actual))
    cases = []""",
            ),
            (
                '        names = ["P", "OUT"]',
                """        if group in "BC":
            j=int(row["parent_idx"])
            for k in ("x","r","v","s"):
                z["P_"+k]=z["OUT_"+k]
            for k in ("obs","road","signed_o","signed_r"):
                dest=dict(signed_o="box_o",signed_r="box_r").get(k,k)
                z["P_"+dest]=z["OUT_"+dest]=z[k][j]
        names = ["P", "OUT"]""",
            ),
            ('if group == "E":', 'if group in "EC":'),
        ],
    )
