"""Shared report generator. The verifier consumes the same public, path-free evidence as a recipient."""

import csv
import io
import json
import math
import os
import statistics
import uuid
import zipfile
from collections import Counter

import verify_release as v
from a_pilot.common import require, digest
from release import (
    SPEC, SMOKE, PROTOCOL_ID, PROTOCOL, COLUMNS, ACCESS, generation, head, pin, plan,
)

DICTIONARY = {
    r["column"]: r
    for r in v.as_csv((v.ROOT / "fields.csv").read_bytes())
    if r["mode"] == "录入"
}
MEAN = set(
    "X AD AE AF AG AH AI AJ AW CS CT CU DH DJ DL DN DP DU DV DW DX DY DZ EH EI EL EM EP EQ ET EU EV EW EX FZ".split()
)
MIN = set("BF BG BM BR BW CB CJ CQ".split())
MAX = set("AK CV DI DK DM DO DQ DT FF FG".split())
METHODS = {
    "A": "原生 Edge CLOSEST_LATERAL",
    "B": "当前及 2 s 历史恒速外推，S v2 DE05 选轨",
    "C": "记录非自车未来，S v2 DE05 选轨",
    "D": "当前及 2 s 历史恒速外推，S v2 DE05 选轨，按需 STOMP R2.7、S–T E02.2 与终选",
    "E": "记录非自车未来，S v2 DE05 选轨，按需 STOMP R2.7、S–T E02.2 与终选",
}
MANUAL = {"V", "EY"}
REASONS = {
    "V": "等待人工审核",
    "EY": "等待人工审核",
    "AW": "无接触机会",
    "BF": "无可观测动态目标",
    "BG": "无可观测静态目标",
    "DA": "缺少可核实的停车线或道路语义",
    "DB": "无可评 STOP 越线机会",
    "DC": "无已确认路权和放行时刻",
    "DD": "无已确认路权和放行时刻",
    "DE": "没有已验收的任务终点及成功定义",
    "DF": "没有已验收的任务终点及成功定义",
    "CZ": "无可用的原生逆向观测",
    "FR": "没有额外编码器",
    "FS": "无预测模块，记录未来读取单列",
    "FT": "没有独立 BEV 解码阶段",
    "FU": "原生 Edge 未单独调用 S v2",
    "FV": "没有调速模块或无可计时调用",
}
for key in "CJ CK CQ CR".split():
    REASONS[key] = "无双方均可观测的完整通过机会"
for key in "BM BR BW CB".split():
    REASONS[key] = "本阶段无实测有限 TTC，右删失和未知分列"
for key in "BJ BO BT BY CC".split():
    REASONS[key] = "本阶段无有效 TTC 观测"
for key in "EH EI EL EM EP EQ ET EU EV EW EX".split():
    REASONS[key] = "没有完整匹配到 6.4 s 的共同起点"
POOLED = dict(
    FN="model_ms",
    FO="gpu_ms",
    FP="controller_ms",
    FQ="service_ms",
    FS="snapshot_ms",
    FU="rank_ms",
    FV="st_ms",
)
CLOCK_KEYS = (
    "snapshot_ms",
    "rank_ms",
    "stomp_ms",
    "st_ms",
    "optimizer_ms",
    "hook_ms",
    "request_to_cmd_ms",
    "mpc_ms",
)
REQUIRED = set(
    "X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN AO AP AQ AR AS AT AU AV AX AY AZ BA BB BC BD BE BH CS CT CU CV CW CX CY DH DI DJ DK DL DM DN DO DP DQ DR DS DT DU DV DW DX DY DZ EA EB EC ED EE EF EG EJ EK EN EO ER ES FW FX FY FZ FF FG".split()
)


def avg(data):
    return statistics.fmean(data) if data else None


def percentile(data, p):
    return v.pct(sorted(data), p) if data else None


def reduce_values(key, scenes):
    vals = [s["cells"][key] for s in scenes if s["cells"][key] is not None]
    if key in ("CK", "CR"):
        count = "CF" if key == "CK" else "CM"
        pairs = [
            (s["cells"][key], s["cells"][count]) for s in scenes if s["cells"][count]
        ]
        n = sum(d for _, d in pairs)
        return sum(u * d for u, d in pairs) / n if n else None, n, "机会加权"
    if not vals:
        return None, 0, "无观测"
    if key in MEAN:
        return avg(vals), len(vals), "场景等权"
    if key in MAX:
        return max(vals), len(vals), "最大值"
    if key in MIN:
        return min(vals), len(vals), "最小值"
    return sum(vals), len(vals), "逐场相加"


def packed_cost(scenes, attempts, hardware):
    starts = [a["start_ns"] for a in attempts]
    ends = [a["end_ns"] for a in attempts]
    time_samples = {
        k: [
            r[k]
            for s in scenes
            for r in s["steps"]
            if r.get(k) is not None and not r["terminal"]
        ]
        for k in CLOCK_KEYS
    }
    blocks = {
        k: dict(
            n=len(a),
            sum_ms=math.fsum(a) if a else None,
            mean_ms=avg(a),
            p95_ms=percentile(a, 0.95),
        )
        for k, a in time_samples.items()
    }
    return dict(
        hardware=hardware,
        concurrent_scenes=1,
        gpu_count=1,
        precision="BF16",
        stages=blocks,
        wall_h=(max(ends) - min(starts)) / 3.6e12 if starts else None,
        allocated_gpu_h=sum(a["gpu_seconds"] for a in attempts) / 3600,
        cache_new_bytes=sum(a["cache_bytes"] for a in attempts),
        allocated_bytes=sum(s["allocated_bytes"] for s in scenes),
        total_attempt_bytes=sum(a["allocated_bytes"] for a in attempts),
        timing="GA 从首次认领至最后封存，含等待、下载、中断及技术重试。GB 串行 Compose 分配时间含重试。GC 为采纳的原始场次目录实际分配，不含共享缓存与汇总包。FZ 为资产就绪后 prepare 至 execute 返回。早期 SMOKE 由就绪文件时间至返回时间估计，见逐场 launcher_basis。",
        rpc="FH–FO、FQ 含预热后所有真实有效请求及末节点诊断。FP 及控制成本排除强制段。EA 仅发控，EB 含强制段。FW–FY 保留两种 RPC 计数。",
        nesting="控制周期按驾驶 RPC 发起至控制 RPC 返回，含六选一和求解。优化器含 parent、STOMP、S–T、接纳。阶段计时嵌套，严禁与父计时相加。FU 使用 DE05 查询至评分就绪扣除快照。快照在 C/E 为读取耗时。FV 为 S–T。",
        memory="FF 为单 Edge 进程 CUDA max_memory_allocated，FG 为 nvidia-smi 约 1 Hz 整卡采样峰值，可能漏掉瞬时峰值。约每 10 秒归属进程，外部占用或归属未明须复核。",
    )


def aggregate(run, scenes, attempts, cost, issues):
    g = run["group"]
    n = len(scenes)
    h = cost["hardware"]
    samples = sorted(x for s in scenes for x in s["driver_rpc_ms"])
    human = "等待人工审核"
    notes = Counter(reason for s in scenes for reason in s["missing"].values())
    row = dict(
        N=sum(s["revision"] == "26.01" for s in scenes),
        O=sum(s["revision"] == "26.04" for s in scenes),
        P=sum(
            all(type(s[k]) is bool for k in ("fault", "offroad", "collision"))
            for s in scenes
        ),
        Q=sum(a["technical"] and a["started"] for a in attempts),
        R=sum(s["early_end"] for s in scenes)
        + sum(a["state"] == "NO_VALID_OUTPUT" and not a["adopted"] for a in attempts),
        S=sum(a["started"] for a in attempts)
        - len({a["key"] for a in attempts if a["started"]}),
        T=len(issues),
        U=ACCESS[g],
        V=None,
        W=run["run_id"] + "/scenes.jsonl + attempts.csv",
        DG=f"逐场见 scenes.jsonl 的 coverage、missing 和 TTC 删失。缺少可靠路权、灯相放行和任务终点判据。道路语义与限速覆盖按场另列。空值原因分类 {len(notes)} 种。",
        EY=None,
        EZ=h["name"] + " " + str(h["memory.total"]) + " MiB",
        FA=1,
        FB="Edge BF16，几何规划 CPU" if g != "A" else "Edge BF16",
        FC="单卡单场，外部进程和负载见逐场 gpu 及 cost.json",
        FD=h["parameters"]["unique_parameters"] / 1e9,
        FE=0,
        FH=len(samples),
        FI=sum(x > 100 for x in samples),
        FJ=avg(samples),
        FK=percentile(samples, 0.5),
        FL=percentile(samples, 0.95),
        FM=percentile(samples, 0.99),
        FR=None,
        FT=None,
        GA=cost["wall_h"],
        GB=cost["allocated_gpu_h"],
        GC=cost["allocated_bytes"] / 2**30,
        GD=cost["cache_new_bytes"] / 2**30,
        GE=6 if n else None,
        GF=6 if n else None,
        GG=22 if n else None,
        GH="10 Hz，前广角及长焦各 5 帧，左右前侧与左右后侧各 3 帧，跨度 2 s，RECORDED / V5。"
        + ACCESS[g],
        GI="原序 K=6，64 个未来点，"
        + run["description"]
        + ("，R2.7 基本 8 轮 × 16，按冻结条件修复" if g in "DE" else ""),
        GJ=SPEC["model_repo"] + "@" + SPEC["model_revision"],
        GK=f"Bridge {','.join(run['capture_commits']) or run['bridge_commit']} / analysis {run['analysis_commit']} / native {SPEC['native_commit']} / SDK {SPEC['model_sdk_commit']}",
        GL=run["protocol_id"],
        GM=run["manifest_id"],
        GN=run["description"]
        + "。"
        + run["mode"]
        + "。预热及末节点口径见 cost.json，缺测与证据见 field_audit.json 和 scenes.jsonl，重试、硬件与版本见 attempts.csv 和 run.json。",
    )
    stats = {}
    for k, field in POOLED.items():
        values = [
            r[field]
            for s in scenes
            for r in s["steps"]
            if r.get(field) is not None
            and (not r["terminal"] or k in {"FN", "FO", "FQ"})
            and (k != "FS" or g in "BD")
        ]
        row[k] = avg(values) if k in {"FS", "FU", "FV"} else percentile(values, 0.95)
        stats[k] = (
            len(values),
            "合并有效请求" if k not in {"FS", "FU", "FV"} else "有效发控阶段",
        )
    for k in "FH FI FJ FK FL FM".split():
        stats[k] = (len(samples), "预热后有效驾驶 RPC")
    for k in COLUMNS - row.keys():
        row[k], denom, op = reduce_values(k, scenes)
        stats[k] = (denom, op)
    incomplete = any(s["early_end"] for s in scenes)
    if incomplete:
        row["X"] = None
        row["GN"] += (
            " 发生无有效输出。N/O 计入已核验的驾驶失败。P 只含安全标志齐全的场次，X 不发布子集平均。全窗指标仅供诊断，见逐列分母。"
        )
    audit = {}
    for k, d in DICTIONARY.items():
        per = k in stats and k not in POOLED and k not in "FH FI FJ FK FL FM".split()
        loc = (
            "scenes.jsonl → cells." + k
            if per
            else "scenes.jsonl → steps"
            if k in stats
            else "attempts.csv + cost.json + run.json + scenes.jsonl"
        )
        count = (
            sum(s["cells"][k] is not None for s in scenes)
            if per
            else (n if row[k] is not None else 0)
        )
        den, op = stats.get(k, (n, "版本、尝试或组级汇总"))
        if k in MANUAL:
            den, op = 0, human
        audit[k] = item = dict(
            source=d["source"] + " / " + d["key"],
            rule=d["rule"],
            unit=d["unit"],
            detail=loc,
            denominator=den,
            reduction=op,
            coverage=dict(available_scenes=count, valid_scenes=n),
            check="experiments/exporter.py aggregate + verify_release + tests/test_release.py",
        )
        if k == "X" and incomplete:
            item["reason"] = "缺少提前结束场次的原生共同终点评分，不以已完成子集代替。"
        elif row[k] is None:
            item["reason"] = REASONS.get(k, "没有可核验样本，查看 unresolved")
        elif row[k] == 0:
            item["zero"] = "已核实为零"
    require(row.keys() == COLUMNS, "183-column mapping")
    return {k: row[k] for k in DICTIONARY}, audit


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def as_csv(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def payload(root, rows, scenes, attempts, meta, issues):
    group, mode = rows[0]["group"], rows[0]["mode"]
    require(
        mode == meta["mode"]
        and (
            root.parent.name == mode
            if mode == "SYNTHETIC"
            else root.parent.parent.name == mode
        ),
        "output namespace",
    )
    expected = (
        plan(group, mode, version=generation(rows[0]))
        if mode == "SMOKE"
        else plan(group, mode)
    )
    require(rows == expected, "unscheduled rows")
    dispatch = {r["scene_id"]: r for r in rows}
    by_scene = {s["scene_id"]: s for s in scenes}
    require(
        len(by_scene) == len(scenes) and by_scene.keys() <= dispatch.keys(),
        "unexpected or duplicate scene",
    )
    ids = {a["attempt_id"] for a in attempts}
    require(len(ids) == len(attempts), "duplicate attempt")
    used = [a["attempt_id"] for a in attempts if a["adopted"]]
    require(
        set(used) == {s["attempt_id"] for s in scenes} and len(used) == len(scenes),
        "attempt linkage",
    )
    for s in scenes:
        r = dispatch[s["scene_id"]]
        require(
            all(s[k] == r[k] for k in ("group", "mode", "uuid", "revision", "key"))
            and s["valid"],
            "source or run identity",
        )
        if s["early_end"]:
            require(
                s["end_reason"] == "NO_VALID_OUTPUT"
                and s["official_u"] is None
                and not s["score_verified"]
                and any(
                    issue["attempt_id"] == s["attempt_id"]
                    and issue["state"] == "NO_VALID_OUTPUT"
                    for issue in issues
                ),
                "missing planning failure",
            )
            continue
        require(
            s["score_verified"]
            and abs(s["official_u"] - s["recomputed_u"]) <= 1e-9
            and s["official_u"] == s["cells"]["X"],
            "U discrepancy",
        )
        require(not s["fault"] or s["collision"], "fault must imply collision")
        require(
            s["driver_rpc_ms"] == [t["driver_ms"] for t in s["steps"]]
            and all(math.isfinite(x) and x >= 0 for x in s["driver_rpc_ms"]),
            "RPC coverage",
        )
        require(
            all(s["cells"][k] is not None for k in REQUIRED), "missing critical field"
        )
    assets = [
        {
            k: s[k]
            for k in (
                "scene_id",
                "uuid",
                "revision",
                "asset_sha256",
                "t0_us",
                "render_us",
                "t_star_us",
                "replicate",
            )
        }
        for s in sorted(scenes, key=lambda x: x["scene_id"])
    ]
    status = "COMPLETE" if not issues and len(scenes) == len(rows) else "PARTIAL"
    description = METHODS[group]
    if "progress_version" in rows[0]:
        description += "，DE07 按原六条车身中心 XY 弧长中位数计算规划进度"
    if "final_version" in rows[0]:
        description += "，DE06 原始父轨迹与完整优化池统一终选，必要时受约束减速"
    run = dict(
        schema=SPEC["schema"],
        mode=mode,
        group=group,
        status=status,
        method=SPEC["groups"][group],
        description=description,
        run_id=pin([mode, group, meta["commit"], [a["attempt_id"] for a in attempts]])[
            :24
        ],
        bridge_commit=meta["commit"],
        analysis_commit=head(),
        native_commit=SPEC["native_commit"],
        model_sdk_commit=SPEC["model_sdk_commit"],
        source_manifest_sha256=v.DIGEST,
        protocol_id=PROTOCOL_ID,
        protocol=PROTOCOL,
        manifest_id=pin(assets),
        method_id=rows[0]["method_id"],
        configuration=meta["configuration"],
        software=meta["software"],
        model=SPEC["model_revision"],
        weights=SPEC["model_snapshot"],
        capture_commits=sorted(
            {s.get("capture_commit", meta["commit"]) for s in scenes}
        ),
        asset_commits=SPEC["scene_commits"],
        images=SPEC["home_image_reference"],
        planned=len(rows),
        actual=len(scenes),
        seed_policy=PROTOCOL["seed"],
        randomness="session seed + inference_count，逐步 CPU/CUDA 状态在 NAS",
    )
    for key in ("final_version", "progress_version"):
        if key in rows[0]:
            run[key] = rows[0][key]
    cost = packed_cost(scenes, attempts, meta["hardware"])
    row, audit = aggregate(run, scenes, attempts, cost, issues)
    checks = dict(
        coverage_ok=len(scenes) == row["P"] == len(rows),
        official_score_ok=bool(scenes) and all(s["score_verified"] for s in scenes),
        access_ok=bool(scenes) and all(s["access_verified"] for s in scenes),
        cost_ok=bool(row["FH"]) and all(s["cost_verified"] for s in scenes),
        sources="scenes.jsonl / steps, denominator, modules, official, control, gpu; attempts.csv / seal_sha256",
        issues=issues,
        score_observed=sum(s["score_verified"] for s in scenes),
        early_stops=sum(s["early_end"] for s in scenes),
        score_max_error=row["AK"],
        unique_keys=len(by_scene),
        missing=[k for k, x in row.items() if x is None],
        clock_ok=all(
            s["actual_end_us"] == s["t_star_us"]
            and s["last_control_us"] == s["t_star_us"] - 100000
            for s in scenes
        ),
        deliveries=sum(s["control"]["delivered"] for s in scenes),
        solver_failed=row["EC"],
        held=sum(s["control"]["held"] for s in scenes),
    )
    if not all(
        checks[k]
        for k in (
            "coverage_ok",
            "cost_ok",
            "official_score_ok",
            "access_ok",
            "clock_ok",
        )
    ):
        run["status"] = "PARTIAL"
    text = f"""# AE01.1 {group} · {mode} · {run["status"]}

{description}。覆盖 {len(scenes)}/{len(rows)}，技术失败 {row["Q"]}，未解决 {row["T"]}，有证据的 AR 事件 {row["AR"]}，提前结束 {row["R"]}。
官方同窗 U 均值 {row["X"]}，计分窗有责或驶离 {row["AA"]}，驾驶全窗有责或驶离 {row["AO"]}，全窗任意接触 {row["AL"]}。
驾驶 RPC {row["FH"]} 次，P95 {row["FL"]} ms，分配 {row["GB"]} GPU·h，结果 {row["GC"]} GiB。
正常驾驶的计分可在共同终点前结束，安全窗保留末状态。无有效输出会提前结束，保留其决策前缀、成本与未发控证据，不补分，整组进入 PARTIAL。发控不含末节点。优化计时嵌套见 cost.json。
未提供可信放行事件及任务成功判据。人工审核 V、EY 待填。逐列分母、证据和空值见 field_audit.json。
解压后执行 `sha256sum -c SHA256SUMS`。使用同版本仓库的 `python3 -B experiments/check_package.py ZIP_PATH` 重算。
NAS 索引以 {mode}/<attempts.csv 中的 capture_commit>/{group}/ 为根，按 attempts.csv 中相对路径核查。SYNTHETIC 无真实驾驶记录。SMOKE 不计入正式分母。
"""
    files = {
        "README.md": text.encode(),
        v.MAN: (v.ROOT / v.MAN).read_bytes(),
        "LICENSE-AlpaSim.txt": (v.ROOT / "LICENSE-AlpaSim.txt").read_bytes(),
        "attempts.csv": as_csv(attempts),
        "scenes.jsonl": b"".join(encode(s) + b"\n" for s in scenes),
    }
    files["preflight.json"] = encode([a for a in attempts if not a["started"]])
    for key, val in dict(
        run=run, master_row=row, field_audit=audit, checks=checks, cost=cost
    ).items():
        files[key + ".json"] = encode(val)
    if mode == "SMOKE":
        files["smoke_dev.csv"] = as_csv(SMOKE)
    files["SHA256SUMS"] = "".join(
        f"{v.sha(data)}  {key}\n" for key, data in sorted(files.items())
    ).encode()
    return run, files


def write_zip(target, files, guard, validate):
    guard()
    tmp = target.parent / ("." + uuid.uuid4().hex + ".tmp")
    with zipfile.ZipFile(
        tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for key, data in sorted(files.items()):
            info = zipfile.ZipInfo(key, (2026, 12, 29, 0, 0, 0))
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    validate(tmp)
    guard()
    sha = digest(tmp)
    if target.exists():
        require(
            sha == digest(target), "Existing package differs. Preserve and investigate."
        )
        tmp.unlink()
    else:
        tmp.rename(target)
    check = target.with_suffix(".zip.sha256")
    line = f"{sha}  {target.name}\n"
    if check.exists():
        require(check.read_text() == line, "Package sidecar mismatch")
    else:
        side = tmp.with_suffix(".sha256")
        side.write_text(line)
        side.rename(check)
    print(target.resolve(), sha, flush=True)
    return sha
