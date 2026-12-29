"""Write the paired report strictly from already assembled, signed evidence."""

import os
from pathlib import Path
import numpy as np
from step_C.online_c02.local import P, O, rows, save, write
from .tables import RESULT, HIST, KIT

T = Path(os.environ["T"])


def table(name):
    return rows(RESULT / (name + ".csv"))


def num(r, k):
    return float(r[k])


def avg(data, k):
    return np.mean([num(v, k) for v in data])


def calc(data, k):
    return sum(int(r[k]) for r in data)


def md(headers, records):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, line)) + " |" for line in records],
        ]
    )


def paired(v, k, fmt=".3f", scale=1):
    a, b = v
    x = num(a, k) * scale
    y = num(b, k) * scale
    return f"{x:{fmt}} → {y:{fmt}} ({y - x:+{fmt}})"


def report():
    raw = table("sessions")
    complete = [r for r in raw if r["status"] == "PASS"]
    reviewed = [r for r in raw if r["status"] in ("PASS", "NO_VALID_OUTPUT")]
    stops = table("stops") if len(complete) < len(reviewed) else []
    base = {r["label"]: r for r in rows(KIT / "reference/ABC_outcomes.csv")}
    outcomes = {r["label"]: r for r in table("outcomes")}
    resources = {r["label"]: r for r in table("resources") + table("baseline_costs")}
    stages = table("phase_costs")
    risks = table("risk_summary")
    costs = table("costs")
    contacts = read_contacts()
    attempts = table("attempts")
    lines = ["# DE03 · 原生闭环五场配对验证", ""]

    def add(text):
        lines.extend([text, ""])

    extra = table("technical") if (RESULT / "technical.csv").exists() else []
    summary = dict(
        technical_attempts=extra,
        root=str(P),
        complete=len(complete) == 10,
        valid_sessions=len(complete),
        reviewed_sessions=len(reviewed),
        no_valid_output=stops,
        reference_pairs=len(outcomes),
        evidence_scope="all issued controls, faults and completed diagnostic nodes",
        groups={},
        sessions=raw,
        official=list(outcomes.values()),
        timing=stages,
        failed_commands=[v for v in attempts if int(v["rc"])],
        history_support="FIRST5",
    )
    add(
        f"本机 RTX 3090 Ti 已独立复核 {len(reviewed)}/10 场的实际数据，{len(complete)} 场抵达共同终点。按 E 后 D 的顺序运行。"
        "同场对照使用已封存的 C02 和 B02，A 只供定位。表内变化量统一为新组减对照。"
        "这些是五个开发场景的观察，各组每个场景只计入一个会话，额外技术尝试单列。"
    )
    summary["raw_attempt_count"] = len(table("runs"))
    summary["all_attempt_controls"] = sum(int(y["intervals"]) for y in reviewed) + sum(
        int(y["published"]) for y in extra
    )
    summary["all_attempt_disk_bytes"] = sum(int(y["bytes"]) for y in table("raw_index"))
    add(
        f"共启动 {summary['raw_attempt_count']} 个独立原生会话。技术中止的前缀也计入时，实际控制 {summary['all_attempt_controls']} 次，原始目录逻辑大小合计 {summary['all_attempt_disk_bytes'] / 1e9:.3f} GB。主表剔除重复的技术尝试，保留算法无输出之前的发控。"
    )
    if outcomes:
        diffs = [
            (u, base[("C" if u["group"] == "E" else "B") + "-" + u["run"]])
            for u in outcomes.values()
        ]
        better = sum(float(u["U_common"]) > float(v["U_common"]) for u, v in diffs)
        less = sum(
            float(u["progress_at_end"]) < float(v["progress_at_end"]) for u, v in diffs
        )
        jerk = sum(
            float(u["jerk_rms_mps3"]) > float(v["jerk_rms_mps3"]) for u, v in diffs
        )
        add(
            f"{len(diffs)} 对完整结果中，{better} 对 U 上升，{less} 对终点进度降低，{jerk} 对 jerk 均方根升高。S4 的后车接触和 S5 的道路净距变化见重点场景，整体优劣仍需更多试验。"
        )
    totals = []
    for g in ("E", "D", "ALL"):
        sub = [a for a in reviewed if g == "ALL" or a["group"] == g]
        if not sub:
            continue
        sums = {
            k: calc(sub, k)
            for k in (
                "nodes",
                "intervals",
                "stomp",
                "nonzero",
                "st",
                "st_attempts",
                "terminal",
                "expected_intervals",
                "expected_nodes",
                "enhanced",
                "P",
                "G",
                "Z0",
                "SEARCH",
                "no_option",
                "no_output",
                "changed",
                "issued_nonparent",
                "changed_request",
                "mpc_changed",
                "byte_equal",
                "mpc_equal",
                "out_mpc_equal",
                "changed_edge_parent",
                "mpc_failed",
                "shape_gt_1mm",
                "timing_gt_1mm",
                "parent_sub_mm",
                "different_cache_pick",
            )
        }
        sums.update(
            scenes=sum(v["status"] == "PASS" for v in sub),
            attempted=len(sub),
            max_pos_m=max(num(v, "max_pos_m") for v in sub),
            max_rot_rad=max(num(v, "max_rot_rad") for v in sub),
            wall_s=sum(num(v, "launcher_s") for v in sub if v["launcher_s"] != "NA"),
            abort_wall_s=sum(
                num(v, "abort_wall_s") for v in sub if v["abort_wall_s"] != "NA"
            ),
            disk_MB=sum(num(v, "disk_MB") for v in sub),
        )
        for k in ("stomp", "changed", "mpc_changed"):
            sums[k + "_pct"] = 100 * sums[k] / sums["intervals"]
        summary["groups"][g] = sums
        totals.append(
            [
                g,
                f"{sums['scenes']}/{len(sub)}",
                sums["nodes"],
                sums["intervals"],
                f"{sums['stomp']} ({sums['stomp_pct']:.2f}%)",
                sums["st"],
                sums["enhanced"],
                sums["P"],
                f"{sums['mpc_changed']} ({sums['mpc_changed_pct']:.2f}%)",
                sums["mpc_failed"],
            ]
        )
    a = summary["groups"]["ALL"]
    add(
        md(
            [
                "组",
                "到达终点/计划",
                "节点",
                "发控",
                "STOMP",
                "S–T 发控",
                "增强",
                "保留 P",
                "MPC 新轨迹",
                "求解失败",
            ],
            totals,
        )
    )
    add(
        f"最大三方误差为 {a['max_pos_m']:.9g} m 和 {a['max_rot_rad']:.9g} rad。"
        f"原生模型父下标恰好等于 Edge 原选且轨迹改变 {a['changed_edge_parent']} 次。"
        f"控制器求解失败次数按返回的 failed_solve_count 累计。完整会话保留至共同终点的所有事件，U 内部截断另列。触发率和新轨迹率分母为实际发控数，含中止前已执行的区间。"
    )
    add(
        f"覆盖 {a['nodes']}/{a['expected_nodes']} 个决策节点、{a['intervals']}/{a['expected_intervals']} 个控制区间、{a['terminal']} 个末节点。S–T 实际进入 {a['st_attempts']} 次，完成并发控 {a['st']} 次。{a['no_output']} 个决策无有效输出。"
    )
    for x in stops:
        label = x["label"]
        r = next(y for y in reviewed if y["label"] == label)
        e = [u for u in table("events") if u["label"] == label]
        add(f"## {label} 无合格输出")
        add(
            f"第 {int(x['step']) + 1} 次决策（step {x['step']}，{x['t0_us']} µs）中止，原定终点 {r['planned_end_us']} µs，少 {int(r['expected_intervals']) - int(r['intervals'])} 次控制。已执行 {r['intervals']} 次，{r['mpc_changed']} 次采用改变后的轨迹。已观测 {len(e)} 个节点中，原生逐帧复算碰撞 {sum(float(z['collision_any']) > 0 for z in e)} 帧、路外 {sum(float(z['offroad']) > 0 for z in e)} 帧。全窗 U、进度、舒适性与耗时配对剔除该场，B 组对照原值仍在 reference。"
        )
        add(
            f"六条候选中 F=1 的有 {sum(z['F'] == 'True' for z in table('scores') if z['label'] == label and z['step'] == x['step'])} 条。获选下标 {x['parent_idx']} 的 S={x['P_S']}、Q={float(x['P_Q']):.6f}，F={x['P_F']}，最低纵向速度 {float(x['P_v_min']):.6f} m/s。道路开关关闭，ZT 进入一次，在零偏移路径拟合处因 reverse segment 被拒，未进入束搜索。障碍规划层首次触及第 {x['P_first_c']} 帧，原始重叠在第 {x['P_raw_tick']} 帧，均为预测。"
        )
        last6 = [
            v for v in table("scores") if v["label"] == label and v["step"] == x["step"]
        ]
        add(
            md(
                ["下标", "Edge 原选", "P", "S", "Q", "F", "障碍规划层首帧"],
                [
                    [
                        u["k"],
                        u["edge"],
                        u["win"],
                        f"{float(u['S']):.6f}",
                        f"{float(u['Q']):.6f}",
                        u["F"],
                        u["first_c"],
                    ]
                    for u in last6
                ],
            )
        )
        add(
            f"冻结排序先比较 S，只有同分时才比较 Q。即使另一条候选 F=1，也不允许在 P 失败后改发它。按 step_E/stomp_r2/prepare.py 的 rebuild 和 step_E/stomp_e01/parent.py 第 40 行 fit 的两端平均朝向投影，P 从未来第 {x['first_rejected_tick']} 个区间起有 {x['rejected_segments']} 段小于 −2 mm 容差，最小 {1000 * float(x['min_forward_m']):.3f} mm。step_E/st_e02/planner.py 第 149 行另检查最低速度。详见 tables/fit_segments.csv 与 figures/{label}_rejection.png。"
        )
        add(
            "原生进程以 Rejected 异常退出，留下 fault 输入与调用计数，未写常规 no_output.json。封存后从 ASL 和 21 帧前缀重建的全部输入逐项一致。冻结的 fit 复现同一拒绝，P 资格为 F+motion 拒绝，final(P, None) 也无输出。因此按 NO_VALID_OUTPUT 归档。未重抽模型、换候选、补控制或补 U。故障输入、重算 P、调用栈和封存摘要分别见 evidence、tables/stops.csv 和 attempts。异常退出缺少末次模块和容器实际挂载清单、末步选路计时、原生汇总及 parquet，能核查启动导入、部署配置、实际代码和已发控链。"
        )
        add(
            "十场总验收未通过。原版 check_pilot 与 compare 的退出记录在 audit_results。完成的每一场单独按原版检查，中止场按实际时钟前缀检查。paired.csv 只包含两侧均到达预定终点的指标，差值按原 compare 的字段与方向计算。"
        )
    if extra:
        add("## 技术中止及重试")
        for v in extra:
            folder = O / "attempts" / v["label"] / v["attempt"]
            unscored = rows(folder / "unscored.csv")
            missing = [x for x in unscored if x["rm"] == "6"]
            groups = sorted({x["k"] for x in missing})
            spans = []
            for idx in groups:
                ticks = [int(x["tick"]) for x in missing if x["k"] == idx]
                spans.append(f"下标 {idx} 的第 {min(ticks)}–{max(ticks)} 帧")
            add(
                f"{v['label']} 的 {v['attempt']} 在 step {v['step']} 收到 SDK，而道路查询有 {len(missing)}/384 点为 rm=6，涉及 {'、'.join(spans)}，最大锚点距离 {float(v['peak_anchor_m']):.3f} m，超出 6 m 支持。障碍掩码未知 {v['unknown_obstacle']} 点。step_C/offline_c01/grid.py 第 128 行判定支持，step_B/cv_b01/planner.py 第 47 行在排名前抛出 ProtocolError。该点没有 P、STOMP、S–T 或额外 MPC 请求，未合成分数。"
            )
            add(
                f"这次未计分尝试额外观察 {v['sdk_nodes']} 个节点，{v['published']} 次控制全部独立读回，{v['mpc_changed']} 次实际改变，最大参考误差 {float(v['max_pos_m']):.8g} m / {float(v['max_rot_rad']):.8g} rad。碰撞 {v['actual_collision_frames']} 帧、路外 {v['actual_offroad_frames']} 帧，原始目录 {float(v['raw_MB']):.1f} MB。它们单列于 tables/technical.csv 和 attempts，未混入主表分母。"
            )
            add(
                f"沿用 B02 首次 S4 同类中止的登记方式，实际种子 {v['actual_seed']}，独立技术重试 {v['new_attempts']} 次。原始请求与配置摘要逐项比对，部署差异字段为 {v['settings_diff'].replace('|', ' 和 ') or '无'}。辅助诊断首次读取第 99 步时仅加载最近 21 帧，历史校验要求包含首决策，因此改从预热起点逐帧提交，按原规则只使用最近 21 帧。没有放宽地图支持或重新定义评分。原生采样允许同种子分叉，重试不能消除地图覆盖问题。结果受几何可评分条件限制。"
            )
    add("## 逐场驾驶结果")
    add(
        "各格按“基线 → 本次 (差值)”排列。碰撞、责任和路外是全评价窗内是否发生过事件。进度为固定终点投影相对可达记录距离的百分比，可以超过 100%，与 U 内部的裁剪进度分开。"
    )
    pairs = []
    detail = []
    timed = []
    comparison = []
    for label, u in outcomes.items():
        g, r = label.split("-")
        hist = ("C" if g == "E" else "B") + "-" + r
        v = base[hist], u
        times = resources[hist], resources[label]
        pair = g + "−" + hist
        pairs.append(
            [
                pair,
                paired(v, "U_common"),
                *[paired(v, k, ".0f") for k in ("collision_any", "fault", "offroad")],
                paired(v, "progress_at_end", ".2f", 100),
                paired(v, "net_along_gt_m", ".2f"),
            ]
        )
        detail.append(
            [
                pair,
                *[
                    paired(v, k, ".4f")
                    for k in (
                        "a_rms_mps2",
                        "jerk_rms_mps3",
                        "steer_rate_rms_rad_s",
                        "tracking_rmse_m",
                    )
                ],
                paired(v, "mpc_failed", ".0f"),
            ]
        )
        timed.append(
            [
                pair,
                paired(times, "request_to_cmd_p50_ms", ".1f"),
                paired(times, "request_to_cmd_p95_ms", ".1f"),
                paired(times, "launcher_s", ".1f"),
                u["score_end_reason"],
                u["internal_nodes"] + "/" + u["eval_nodes"],
            ]
        )
        comparison.append(
            dict(
                label=label,
                reference=hist,
                **{
                    k: num(u, k) - num(base[hist], k)
                    for k in (
                        "U_common",
                        "collision_any",
                        "fault",
                        "offroad",
                        "progress_at_end",
                        "a_rms_mps2",
                        "jerk_rms_mps3",
                        "steer_rate_rms_rad_s",
                        "tracking_rmse_m",
                        "net_along_gt_m",
                    )
                },
                wall_s=num(times[1], "launcher_s") - num(times[0], "launcher_s"),
                cmd_p50_ms=num(times[1], "request_to_cmd_p50_ms")
                - num(times[0], "request_to_cmd_p50_ms"),
            )
        )
    summary["deltas"] = comparison
    write(RESULT / "paired_wide.csv", comparison)
    add(
        md(
            [
                "配对",
                "U",
                "碰撞",
                "有责",
                "路外",
                "终点进度 % (百分点)",
                "沿记录轨迹净进度 m",
            ],
            pairs,
        )
    )
    add(
        "舒适性使用 B02 的全控制窗方法。控制器返回的实际加速度、差分 jerk 和转角变化率分别取均方根。跟踪误差为实际下一后轴相对本次参考第一未来点的平面误差。"
    )
    add(
        md(
            [
                "配对",
                "加速度 m/s²",
                "jerk m/s³",
                "转角速率 rad/s",
                "跟踪 RMSE m",
                "MPC 失败",
            ],
            detail,
        )
    )
    add(
        md(
            [
                "配对",
                "请求至控制返回 P50 ms",
                "P95 ms",
                "启动器墙钟 s",
                "U 截断原因",
                "计分/观测节点",
            ],
            timed,
        )
    )
    add("## 开关与接管")
    add(
        md(
            [
                "场",
                "调用/非零",
                "增强",
                "P / G / Z0 / SEARCH",
                "无合格挑战者",
                "实际变化",
                "新 RPC",
                "新 MPC",
                "同弧长差 >1 mm",
                "同时间里程差 >1 mm",
            ],
            [
                [
                    r["label"],
                    r["stomp"] + "/" + r["nonzero"],
                    r["enhanced"],
                    " / ".join(r[k] for k in ("P", "G", "Z0", "SEARCH")),
                    r["no_option"],
                    r["changed"],
                    r["changed_request"],
                    r["mpc_changed"],
                    r["shape_gt_1mm"],
                    r["timing_gt_1mm"],
                ]
                for r in reviewed
            ],
        )
    )
    add(
        "道路开关只检查 P。未来触及 0.5 m 道路层、车身当前连续净距非正或稠密检查不通过，就调用一次原 R2.7，使用主种子和实际偏移、near，仅运行 T。其余节点使用八个零偏移、near=1.25，仅运行 ZT。每次发控只执行一个 E02.2 调速分支，增强为该分支内部搜索。S、Q 及资格比较沿用 E02.2，平分保留 P。"
    )
    add(
        "几何差按公共弧长区间 129 个等距位置比较平面线性插值。时序差比较 64 个相同时间戳的平面累计里程。1 mm 仅用于描述变化尺度，无任何在线筛选。实际变化按 64 点方案哈希，P 直接复用候选消息，新 RPC 和新 MPC 分别按反事实 P 的原生载荷与求解前数组区分。"
    )
    add(
        f"全部 {a['intervals']} 次控制共核验 {65 * a['intervals']:,} 个参考时刻。与原生正向重建逐字节一致的请求 {a['byte_equal']} 次，"
        f"由实收请求重建的 MPC 位置和四元数逐元素完全一致 {a['mpc_equal']} 次，由 OUT 直接重建一致 {a['out_mpc_equal']} 次。"
        f"新轨迹中与父计划的偏差低于三方验收阈值的有 {a['parent_sub_mm']} 次，详见 delivery.csv。"
        f"缓存按 Edge 原生原选逐步复算。若反事实换用上帧下发输出，{a['different_cache_pick']} 个节点的 Edge 选择会改变。"
    )
    add("## 重点场景")
    highlights(add, reviewed, contacts, risks)
    add("## 耗时与资源")
    add(
        "以下分位数按所有有效控制区间合并计算，均为实测墙钟。全链路为 driver 请求起点至控制返回钩子，同历史配对的 request_to_cmd 以控制 RPC 返回为止。同步等待不改变 100 ms 物理步长。"
    )
    phase_names = dict(
        edge="Edge 推理",
        driver="驾驶 RPC",
        obs="D 观测提交",
        snapshot="环境快照或外推",
        score="栅格查询与评分",
        parent="P 复算",
        stomp_called="STOMP 仅调用",
        stomp="STOMP 发控摊销",
        stomp_all_nodes="STOMP 全节点摊销",
        st="S–T",
        accept="接纳",
        optimizer="优化总计",
        prepare="参考构造",
        evidence="证据落盘",
        dispatch="下发至发送钩子",
        mpc="MPC 求解",
        rpc="控制 RPC",
        cycle="两次驾驶请求间隔",
        chain="全链路",
        diagnostic="末节点诊断全程",
    )
    add(
        md(
            ["阶段", "n", "P50 ms", "P95 ms", "最大 ms", ">100 ms %"],
            [
                [
                    phase_names[z["stage"]],
                    z["n"],
                    *[
                        f"{num(z, k):.3f}"
                        for k in ("p50_ms", "p95_ms", "max_ms", "over_100_pct")
                    ],
                ]
                for z in stages
                if z["label"] == "ALL" and z["stage"] in phase_names and int(z["n"])
            ],
        )
    )
    add(
        md(
            [
                "场景",
                "启动器 s",
                "容器 s",
                "规划初始化 ms",
                "首步推理 ms",
                "末节点钩子 ms",
                "峰值显存 MiB",
                "磁盘 MB",
            ],
            [
                [
                    v["label"],
                    *[
                        f"{num(v, k):.1f}" if v[k] != "NA" else "缺测"
                        for k in ("launcher_s", "compose_s", "setup_ms")
                    ],
                    f"{num(next(y for y in costs if y['label'] == v['label']), 'edge_ms'):.1f}",
                    *[
                        f"{num(v, k):.1f}" if v[k] != "NA" else "缺测"
                        for k in ("terminal_hook_ms", "gpu_used_peak_MiB", "job_MB")
                    ],
                ]
                for v in table("resources")
            ],
        )
    )
    add(
        f"完整会话启动器合计 {a['wall_s'] / 60:.1f} 分钟，中止进程另计 {a['abort_wall_s']:.1f} s（含退出）。全部原始会话目录共 {a['disk_MB'] / 1000:.2f} GB，按文件逻辑字节计算，复用的场景和权重不重复计入。逐场和分组分位数见 phase_costs.csv，冷启动独立于决策分位数。"
    )
    for r in table("resources"):
        if r.get("gpu_sampling_break_s", "NA") != "NA":
            tag = r["label"]
            s = float(r["gpu_sampling_break_s"])
            add(
                f"**{tag} 监测中断。** 宿主启动进程收到 SIGTERM（143），原有六个容器继续运行，同一会话没有重启。只重新挂接采样及等待容器自然结束，未重发控制或重跑。两段显存样本相隔约 {s:.1f} s，缺口未插值，显存峰值为观测下限，无法证明其间的 GPU 独占。日志由原 launch.log 与 Docker 时间戳记录共同覆盖。runtime 实际退出码为 0，随后读取容器挂载、镜像和原始日志。该场启动器时间按 request.json 写入至本次服务关闭的时间估算，容器时间从 gpu.csv 创建至关闭计算。额外等待和采证可能影响墙钟对照。逐决策耗时取容器原始单调时钟。详见 evidence/{tag}/support.json。"
            )
    add("## 复核、重试和边界")
    notes(add, summary, attempts)
    (O / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(O / "SUMMARY.json", summary)
    documentation(summary)


def read_contacts():
    f = RESULT / "contacts.csv"
    return [*rows(HIST / "contacts.csv"), *rows(f)]


def highlights(add, complete, contacts, risks):
    roads = table("road")
    speed = table("choices")
    motion = table("motion")

    def focus(label, records):
        return [r for r in records if r["label"] == label]

    def event(label):
        seq = focus(label, contacts)
        if not seq:
            return "无"
        return "；".join(
            f"ID {v['actor']}，{v['first_step']}–{int(v['first_step']) + int(v['samples']) - 1} 步，首触 {v['first_kind']}，首次有责时刻 {v['first_fault_us'] if v['first_fault_us'] != 'NA' else '无'}"
            for v in seq
        )

    def segments(label):
        seq = focus(label, roads)
        start = seq[0]
        keys = ["body_touch", "grid_touch", "offroad"]
        cells = []
        for k in keys:
            pos = np.array([int(r[k]) for r in seq], bool)
            starts = np.flatnonzero(pos & ~np.r_[False, pos[:-1]])
            stops = np.flatnonzero(pos & ~np.r_[pos[1:], False])
            cells.append(
                "、".join(f"{a}–{b}" for a, b in zip(starts, stops, strict=True))
                or "无"
            )
        return [
            label,
            f"{num(start, 'gap_m'):.3f}",
            f"{min(num(v, 'gap_m') for v in seq):.3f}",
            f"{max(num(v, 'depth_m') for v in seq):.3f}",
            calc(seq, "body_halo"),
            *cells,
        ]

    tags = {v["label"] for v in complete}
    add("### S5 道路边界")
    add(
        "净距和侵入单位为米。完整矩形车身相对于同层路缘的连续有符号净距上限为 2 m。负值的绝对值为沿车身轴向内等量收缩至分离所需的深度。表中区间为零起点、两端均含的节点编号。"
    )
    if tags & {"E-S5", "D-S5"}:
        add(
            md(
                [
                    "场",
                    "起点净距",
                    "最小净距",
                    "最大侵入",
                    "净距 ≤0.5 m 节点",
                    "车身触线",
                    "无缓冲栅格接触",
                    "官方路外",
                ],
                [
                    segments(label)
                    for label in ("C-S5", "E-S5", "B-S5", "D-S5")
                    if focus(label, roads)
                ],
            )
        )
    pilot = [dict(v, label=v["group"] + "-" + v["run"]) for v in table("pilot")]
    plans = table("plans")
    for name in ("E-S5", "D-S5"):
        if name not in tags:
            continue
        trigger = [
            u
            for u in focus(name, pilot)
            if u["stomp_calls"] == "1" and u["issued"] == "1"
        ]
        altered = [v for v in trigger if v["p_hash"] != v["out_hash"]]
        steps = "、".join(v["step"] for v in altered) or "无"
        stratum = focus(name, plans)
        add(
            f"{name} 触发 {len(trigger)} 次，触发后保留 P 共 {len(trigger) - len(altered)} 次。实际改变且触发的节点为 {steps}。其余新轨迹来自未触发分支，不能把场景表现全部归因于 STOMP。"
        )
        for v in altered:
            if v["p_ok"] == "1":
                continue
            pair = {z["plan"]: z for z in stratum if z["step"] == v["step"]}
            original, new = pair["P"], pair["OUT"]
            add(
                f"{name} 第 {v['step']} 步的父计划未通过资格检查（{original['reject']}）。P 的 64 帧最小预测车身净距为 {float(original['min_box_r']):.6f} m，下发的 {v['option_method']} 为 {float(new['min_box_r']):.6f} m。这里只比较同一时刻两条计划的未来几何。"
            )
    if "D-S5" in tags:
        add(
            "B-S5 从第 40 步开始连续 13 帧车身触线，第 42–52 步共 11 帧官方路外。两种判据均在第 53 步恢复，按首次接触至首个清除节点计分别需 1.3 s 和 1.1 s。C-S5 的两帧矩形接触没有形成官方路外。"
        )
    add(
        "连续接触按 10 Hz 节点合并，首次清除时间从首个接触节点起算。接触延续到末帧时只报告已观察长度，不外推恢复时刻。起点已有、后续新发、重复和右删失标志均在 segments.csv。栅格、矩形和原生评价的车身定义不同，分别保留。"
    )
    add("### S4 动态交互")
    for g, h in [("E", "C"), ("D", "B")]:
        label = g + "-S4"
        if label not in tags:
            continue
        old = h + "-S4"
        near = [r for r in focus(label, motion) if r["behind_gap_m"] != "NA"]
        desc = ""
        if near:
            least = min(near, key=lambda v: num(v, "behind_gap_m"))
            desc = f"最近后方车体间距 {num(least, 'behind_gap_m'):.3f} m，出现在第 {least['step']} 步，目标 {least['behind_id']}。"
        add(
            f"{old} 的实际接触为{event(old)}。{label} 的实际接触为{event(label)}。{desc}"
        )
    add(
        "B-S4 的目标 11 从第 61 步后向接触起持续 33 帧，第 73 步才出现首次有责接触。U 在第 61 步首次碰撞即截断，因此 U=1 与全窗有责记录同时成立。C-S4 的目标 11 在第 67–84 步连续后向接触，全窗无有责记录。按对象 ID 和连续相交帧合并，首触部位与后续有责帧分开。出现接触并不直接决定 U。原生计分按冻结的事件截断规则调用，完整窗保留所有碰撞与责任变化。"
    )
    add("### S2 低速与其余场景")
    slow = []
    for r in complete:
        tag = r["label"]
        q = focus(tag, speed)
        p, w = focus(tag, risks)
        slow.append(
            [
                tag,
                f"{min(num(x, 'v0') for x in q):.3f}",
                p["near_stop_windows"],
                w["near_stop_windows"],
                p["halo_obs_tick"] + " → " + w["halo_obs_tick"],
                p["grid_obs_tick"] + " → " + w["grid_obs_tick"],
                p["native_collision_tick"] + " → " + w["native_collision_tick"],
                p["native_offroad_tick"] + " → " + w["native_offroad_tick"],
            ]
        )
    add(
        md(
            [
                "场",
                "实测最低速度 m/s",
                "P 近停",
                "OUT 近停",
                "障碍规划层",
                "原始占据",
                "记录交通原生碰撞",
                "原生路外",
            ],
            slow,
        )
    )
    add(
        "近停取任一计划采样速度绝对值小于 0.05 m/s，与是否实际停车分开。后四列统计 P → OUT 的已发控计划窗口数。无输出节点单列，不纳入这些窗口。每个窗口覆盖未来 6.4 s，窗口互相重叠。D 的记录交通只用于封存后的诊断。S1c、S3 使用相同评价，不按结果调整预算或代表性。"
    )


def notes(add, summary, attempts):
    add(
        "本次新增原生 policy 接管、ControllerInput 读回、E 记录未来与 D 已提交观测输入、条件优化、命令链证据和独立归档工具。见 code/step_E/online_de03 和 code/step_D/online_de03。code/active 按组保存实际容器副本，冻结指纹与构建证据见 protocol 和 code/checks。"
    )
    add(
        "运行前 59 项既有测试、12 项任务包测试通过。历史条件回放 1,120 条输出哈希一致，106 次 STOMP，另有 1,130 节点合成接口验证、实际内核、真实历史样本回环与 D 截去后缀复核。step_E/online_de03/check_negative.py 对无输出场次施加 12 个仅驻内存的证据错误，覆盖伪发控、错时、开关与哈希，日志见 portable_negative.log。"
    )
    add(
        "E 使用同一场景的非自车记录未来。D 仅接收已提交的 20 帧预热及当前帧，按当前 ID 作世界平面恒速预测。独立检查运行包、模块路径、接收时间和封存后的前缀，完整会话另检查容器挂载。未发现规划器消费未来自车、旧轨迹或 D 未来交通的证据。该核验覆盖本批观测与代码边界，不能证明任意外部环境的信息隔离。"
    )
    add(
        "新会话命令与分阶段执行清单见 tables/attempts.csv 和 code/checks/receipt.log。新模块均可解析。完整 Ruff 规范检查仍有导入排序、风格等提示，另有三个未使用导入。保留实际运行文件，未为消除提示而改写已执行版本。"
    )
    add(
        "第一次启动原有 B02 测试时缺少 test_cv 导入路径，加入现有 B01 测试目录后通过。历史时钟核对时部分 B02 请求不含 clip，按 B/C 相同资产与 C02 的 clip 绑定核实。E-S2 首次离线复核的轴步长字段与决策序号重名，改用 axis_step 后重新读取同一份封存证据。表格试装时另行分离历史和新 session，处理布尔 F 字段。连续净距复核曾因 CSV 单精度打印引入约 2×10⁻¹⁰ m 的差异，改从各组封存 NPZ 读取原位姿并复算。等待派生诊断时一个离线进程退出，已从封存文件续做。以上均未调整驾驶或评分。"
    )
    add(
        md(
            ["阶段", "场", "退出码", "日志"],
            [
                [v["stage"], v["label"], v["rc"], Path(v["log"]).name]
                for v in attempts
                if int(v["rc"])
            ],
        )
    )
    add(
        "每次启动、技术异常与复核命令见 attempts.csv、runs.csv 和 code/log。容器随 runtime 退出进行 Compose 关闭时，其他服务可能返回 137 或 143，见 container_exit.csv。技术验收另外要求 runtime 成功、无额外发控、无 RPC 超时或后备输出、全时钟和独立读回完整。"
    )
    if summary["complete"]:
        add(
            "全部十场原生会话完成，未发生 NO_VALID_OUTPUT，未发现接管错误或跨场缓存。保留驾驶失败、低分、导航进度不可用和 MPC 异常的逐步记录。"
        )
    else:
        add(
            "部分会话未通过完整验收。见 sessions.csv 与异常证据，未给失败会话补 U 或补帧。"
        )
    add(
        "所有分组均使用相同物理时钟、传感器和终点。相同种子不能保证 GPU 采样逐位相同，闭环一旦分化，后续观察和候选也会改变。记录交通不会对自车反应。五场不能支持总体优劣、实时部署或因果归因。后续宜先对 S4 的后车接近、S5 的边界距离和低速窗口做更多独立重复，再决定是否扩展场景。"
    )
    add(
        "本批未启动正式全量实验或训练，未更新正式成绩表。原始实验根目录为 `"
        + str(P)
        + "`。"
    )


def documentation(summary):
    data = summary["groups"]["ALL"]
    (O / "READBACK.txt").write_text(f"""DE03 独立核验

完整到达固定终点 {summary["valid_sessions"]}/10 场，无合格输出 {data["no_output"]} 次。原始 ASL 覆盖核验见每场 evidence 下的 gate.json 与 code/log。共 {data["nodes"]} 个节点，{data["intervals"]} 次控制，{data["intervals"] * 65} 组 OUT、请求和求解前参考对照。最大三维误差 {data["max_pos_m"]:.12g} m，最大相对旋转误差 {data["max_rot_rad"]:.12g} rad。

封存后从 USDZ 非自车交通、ASL 消息、SDK 原数组、控制器状态复算。选择不采用在线 winner，按 S、Q、Edge 和下标重排。每个发控节点重建 P、触发条件及正确分支，逐项比较原始得分、有效性、搜索候选与输出哈希。通过真实控制回执、物理校正和下一帧观测核对推进。控制器参考是求解前抓取的 ControllerInput。tracking_rmse_m 单列实际跟踪偏差。

离线包根目录执行 python3 -B verify.py。该程序不依赖仿真、GPU 或本机仓库。它从精简数组复算排序、轨迹哈希及 65 点三方误差，检查输入时间、控制顺序、端点和配对。原始 ASL、传感器流、稠密树与权重不在包内。验包不能取代本机完整封存复算。外部新解压检查日志在 {P}/return_check.log。
""")
    (O / "REPRODUCE.md").write_text(f"""# DE03 复现

## 脱离仿真的核验

在新目录解压后执行下列命令。需要 Python 3.12、NumPy 和 SciPy，无需联网或 GPU。

```bash
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py
```

以下两条任务包原版命令要求十场全部完整。若存在无输出决策，它们会明确报错。请与 audit_results 中保留的原始退出日志比对。verify.py 会复核各场完整或中止范围，绝不补齐缺口。

```bash
python3 -B audit/check_pilot.py tables/pilot.csv
python3 -B audit/compare.py tables/pilot.csv tables/outcomes.csv
```

## 本地原始证据

本批运行根目录为 `{P}`。以下命令按索引定位文件并验证摘要。使用已有原始数据，不会启动服务。

```bash
export P={P}
python3 -B - <<'PY'
import csv, os, pathlib, hashlib
base = pathlib.Path(os.environ["P"])
for r in csv.DictReader(open("tables/raw_index.csv")):
    p = base / r["path"]
    if r["label"] == "E-S5" and (p.name.endswith(".asl") or p.name == "choice_000.npz"):
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest() == r["sha256"]
        print(p)
PY
```

## 本机代码

源码仓库、原生仓库及版本见 code/revision.json。原生服务使用挂载的临时插桩副本。code/active/E 和 D 保存实际运行的 overlay 和 extension，余下代码按 Bridge 目录归档。依赖本地已安装官方环境、研究目录和本次原任务包。使用已冻结的分数、STOMP 和速度内核。复核之前保留关联批次，运行记录与依赖按 code/checks 和 tables/inputs.csv 核实。

在 Bridge 仓库根目录可复算已有会话。audit 会重建派生表，原始运行目录只读。

```bash
cd {os.environ["R"]}
export P={P} D={P}/analysis
bash step_E/online_de03/run.sh audit E-S2
```

如需全新复现十场，使用 `bash step_E/online_de03/run.sh new`，仅在独占 GPU 上运行。记录新打印的 P 和 D，再按 code/step_E/online_de03/README.md 执行 post、package。断点继续使用 resume。不得把历史 SDK、原始未来自车或 E02 偏移用作在线输入。在线运行与离线报告阶段分开。核验用原始参考与对照分支不会传回规划器。
""")
    (RESULT / "README.md").write_text("""# 证据索引

- technical.csv 单列排名前地图未知的首次尝试。attempts 下保留 384 个查询点以及 SDK、逐决策控制、实测事件和精简数组。重试使用不同 UUID。

- stops 记录异常节点和重算的 P。中止时 pilot 最后一条已观测节点为 issued=0、terminal=0。scores 包含该节点的重算分项，observations 和 cache 保留该时刻。geometry、recorded、replay_check、costs 只覆盖已完成的决策。events 中 PREFIX_ONLY 仅供诊断，无全窗成绩。
- sessions、runs、attempts、container_exit、clocks、inputs、raw_index 分别对应独立验收、运行尝试、进程记录、容器关闭、预定时钟、复用输入和原始目录索引。时间戳为微秒，单调计时原值为纳秒。
- pilot 为原协议校验表。choices、scores、geometry、recorded、observations、prefix_checks、replay_check 和 cache 覆盖每步输入、六条提议、S v1 分项、世界、D 帧提交与前缀、封存后对照及缓存。recorded 中 b_idx 与 b_first 是复用 B02 字段名，表示该组当前选择器的结果。E 的记录交通对照与自身相同。
- optimizer、plans、plan_risk、risk_summary 分别保存开关、分支与偏移、搜索各阶段、P 与 OUT 的风险和窗口总数。负净距为相交侵入。grid 为 0.25 米栅格原始重叠，halo 为 0.5 米规划层，body 为矩形车身，native 为独立原生车身和地图。计划 first 字段按 1–64 计，0 表示未触及。
- controls 保存 MPC 状态、原始 RPC 摘要、求解前实收文件摘要、控制、地面修正与下一帧。delivery 比对同一传输路径上的 P 与 OUT。完整会话末行为无控制诊断，中止会话仅保留已执行控制。evidence 下 proposals.npz 包含实收六条 float32 数据、实测位姿及初值，native.npz 保存 64 点 OUT 和两套 65 点实收时间、位置和 xyzw 旋转，detail.npz 为未加缓冲距离和运动数组。
- events、motion、contacts、road 和 segments 为实测状态、原生事件、接触区间与完整车身净距。road 和 segments 包含配对的历史组。官方评分截断不删除后续真实节点。outcomes 的 issued_switch 为相对 Edge 原选下发不同方案的次数，sessions.changed 为相对 P 的次数。原始表和配对差值见 paired、paired_wide 及 timing_pairs。
- costs 是每步分段墙钟。快照构建与后续栅格查询分开计时。phase_costs 的 stomp_called 只看触发节点，stomp 按发控区间摊销，stomp_all_nodes 包含零成本末节点。resources 和 baseline_costs 与 B02 使用相同口径。阶段有包含关系，不可直接相加。NA 为未观测或不适用。
""")


if __name__ == "__main__":
    report()
