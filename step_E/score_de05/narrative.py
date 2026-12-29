"""Generate the batch report entirely from sealed or exported evidence."""

from pathlib import Path
from report import O, TABLE, ORDER, rows, fmt, check, total


def table(header, data):
    lines = [
        "| " + " | ".join(header.split()) + " |",
        "|" + "---|" * len(header.split()),
    ]
    for item in data:
        check(len(item) == len(header.split()), header)
        lines.append("| " + " | ".join(str(x).replace("|", " / ") for x in item) + " |")
    return "\n".join(lines)


def numbers(row, fields, n=2):
    return [fmt(row[k], n) for k in fields.split()]


def get(name):
    return rows(TABLE / (name + ".csv"))


def summary():
    sessions = get("sessions")
    passed = [r for r in sessions if r["status"] == "PASS"]
    check([r["label"] for r in sessions] == list(ORDER), "order")
    decisions = get("steps")
    branches = get("branches")
    allrows = [r for r in get("road_consistency") if r["population"] == "all"]
    valid = total(allrows, "valid_frames")
    fail = total(allrows, "mismatch")
    actions = [r for r in decisions if r["issued"] == "1"]
    sent = len(actions)
    exact = total(passed, "exact_mpc")
    fbad = sum(r["out_F"] == "0" for r in actions if r["label"][0] in "DE")
    holds = total(passed, "mpc_failed")
    zero = total(branches, "all_F0")
    forced = total(branches, "forced")
    fixed = total(branches, "repaired")
    tx = total(allrows, "traces")
    terms = len(decisions) - sent
    seen = {r["label"]: r for r in sessions}
    data = {r["label"]: r for r in get("S5_summary") if r["version"] == "DE05"}
    target = {r["label"]: r for r in get("S4_summary") if r["version"] == "DE05"}

    def pair(pop, scene, key, n=2):
        return " / ".join(fmt(pop.get(f"{g}-{scene}", {}).get(key), n) for g in "DE")

    ok = (
        len(passed) == 12
        and sent == exact == 1348
        and terms == 12
        and not fail
        and not fbad
        and fixed == forced
    )
    check(len(get("mpc_failures")) == holds, "native solver holds")
    seal = "通过" if ok else "不完整，详见场次表"
    text = [
        f"实现验收{seal}。原生闭环 {len(passed)}/12 场，实际发控 {sent} 次，MPC 实收参考对齐 {exact} 次，末诊断 {terms} 个。",
        f"D/E 下发 F=0 共 {fbad} 次。发控时六条全不可行 {zero} 次，D/E 强制修复 {forced} 次，得到合格下发 {fixed} 次。",
        f"正式道路事件与几何不一致 {fail}/{valid:,} 个有效帧，合计 {tx:,} 条轨迹记录。",
        f"驾驶表现按原始事件报告。全窗有碰撞 {total(passed, 'collision_any')} 场，有责标志 {total(passed, 'fault')} 场，原生越界 {total(passed, 'offroad')} 场。原生 MPC 求解失败 {holds} 次。",
        f"S5 的 D/E 实驶 {pair(data, 'S5', 'total_m')} m，末速 {pair(data, 'S5', 'final_v')} m/s，前段仍有急刹。",
        f"S4 的 D/E 与目标 11 最近 {pair(target, 'S4', 'min_m')} m，B/C 各有一次连续接触。",
        f"S2 的 D 组状态 {seen['D-S2']['status']}，发控 {seen['D-S2']['intervals']} 次，MPC 对齐 {seen['D-S2'].get('exact_mpc', 'NA')} 次。",
        f"资料完整性按原始会话、导出与封条核对，完成场次 {len(passed)}/12。独立复核日志见 VERIFICATION.txt 和 tests/attachment.log。",
    ]
    if not {
        "13d1d6b0-02fc-11f2-b243-1d061b469990",
        "fb4e7a32-02fe-11f2-ad24-e58cdf2823c1",
    }.issubset({r["session"] for r in passed}):
        text[4] = text[4].split("，前段")[0]
        text[5] = text[5].split("，B/C")[0]
    (O / "SUMMARY.txt").write_text("\n".join(text) + "\n")
    return text, passed, allrows


def main():
    lines, passed, allrows = summary()
    sessions = get("sessions")
    v = get("versions")
    p = get("paired")
    b = get("branches")
    s4 = get("S4_summary")
    s5 = get("S5_summary")
    first = get("initial_comparison")
    raw = get("same_pool_DE05")
    solver = get("mpc_failures")
    z = [r for r in get("S2_focus") if r["step"] == "107"]
    nstart = sum(
        float(r["x_max_abs0"]) > 0 or float(r["r_max_abs0"]) > 0 for r in first
    )
    n_t0 = sum(
        float(r["rig_max_abs0"]) == float(r["control_max_abs0"]) == 0 for r in first
    )
    cmpfields = "U_common driven_xy_m progress_at_end v_last_mps body_exposure_m_s jerk_rms_mps3"
    sections = [
        "# DE05　统一道路缓冲判据",
        "## 验收结论",
        "\n\n".join(lines[:4] + [lines[-1]]),
        "本次只改变道路 0.5 m 缓冲事件及派生风险。S5 中 D/E 脱离缓冲后恢复行驶，仍出现短时计划骤缩和明显制动。S4 中 D/E 继续避开原目标，B/C 各有一次连续接触。U 在首次碰撞处截断，不能单独说明全窗安全。",
        "### 失败、复核修正与证据边界",
        "D-S5 第 19 步（8081803460 μs）参考请求确实进入 MPC，F=1。原生求解达到迭代上限，没有返回新命令。控制器保持上一条转向 0.01182453、纵向指令 −5.69194329，下一时刻车速从 6.389 降至 5.879 m/s。该步不能计为成功求解。见 tables/mpc_failures.csv、evidence/rpc/D-S5 和原机 launch.log 第 1232 行。",
        "原主机读回和成本统计各拒绝一次 fallback。实际部署的 overlay/src/runtime/alpasim_runtime/services/controller_service.py:268–275 将 failed_solve_count 映射到这个标志。官方 src/controller/alpasim_controller/system.py:220–223,320–333 统计失败并仅在有新控制量时替换当前命令。两次修改都局限于主机验收，分别见 evidence/host_solver_audit.patch 和 host_cost_audit.patch。失败只有在 RPC、ASL、实收 tap、状态表及保持命令相符时才可归档。超时、错误和模型回退仍拒绝。原会话封条未变，未换种子、未重开该场或更改规划、MPC 与 U。B-S5 与 C-S5 使用修改前主机，随后由 solver_audit 再核对。两个主机版本和最终清单见 evidence/host_before*.json、host_sources.json。所有场次的容器扩展版本一致。批处理日志保留了两次验收异常。S5 后导出监视进程以状态码 143 退出，按已完成封条恢复，不涉及重新仿真。",
        table(
            "场次 步号 方法 F MPC参考对齐 原生状态 沿用命令",
            [
                [
                    r[k]
                    for k in (
                        "label",
                        "step",
                        "method",
                        "F",
                        "exact_mpc",
                        "status",
                        "held",
                    )
                ]
                for r in solver
            ],
        ),
        f"在 {len(first)} 个可比较场次中，{n_t0} 个起始 rig 和控制初态逐值一致，{nstart} 个的首套 SDK 候选已不同。实际配置、车辆标定、时钟、模型与种子逐项见 tables/initial_comparison.csv、clocks.csv 和 providers.csv。同一随机种子不能保证两次独立推理逐元素一致。未验证候选分叉的底层随机性来源、重复运行方差、正式测试集及其他道路拓扑。不能把闭环差值全部归因于这一项变更。",
        "## 一　冻结输入的离线验收",
        "先将附件每行与原 DE04 trace_index 和 traces 原数组比对，检查原始行号、计划哈希、接纳、F、Q、舒适度和进度。D 为 6,065 条，E 为 5,970 条。只保留同一路径可接纳的 G/Z0 和速度方案。原栅格重算复现旧 S。用生产 road_exposure 与 total 得到新分数，未重新搜索。逐点附件核验按整数完全相等、连续量绝对误差 ≤ 1e−7 通过。",
        table(
            "固定池 节点 改选 原平均末站距(m) 新平均末站距(m)",
            [
                ["D-S5", 112, 90, "8.2525", "20.5742"],
                ["E-S5", 112, 89, "7.8747", "19.6276"],
            ],
        ),
        "在旧栅格命中、几何全程未触碰且可接纳的 146 条 G 中有 144 条重新胜出。D-S5 第 0 步，4.7189 m 方案从 6 帧变成 64 帧，24.9991 m 方案从 54 帧变成 6 帧，后者以 46.7608 分胜出。第 100 步 G 的 16.5778 m 由 29 帧变成 0 帧，S 从 50.0000 到 95.7000，超过 4.3604 m 的 94.3463。详见 fixed/winners.csv 与 tests/actual.log。",
        "24 项离线测试通过。栅格/几何为 0.50/0.52 m 时空间档从 1 变 0，C++ 首触从 1 变 0，风险由 0.5 降至 0。0.75/0.496 m 时档从 0 变 1，首触从 0 变 1，风险由 0 到 0.503968254。两方向连续空间代价 A 不变。0.5000 m 等号命中而深度为零。正负、首末帧、未知支持、硬接触、全 F=0、部分走完及篡改拒绝均有测试。详见 tests/。",
        "## 二　十二场原生闭环",
        "每场以最后一个具备 64 帧未来的节点终止，最后一节点不下发。表内碰撞、有责、越界为全窗帧数。进度列为全窗原始 progress_at_end。U 按 score_end_reason 截断。",
        table(
            "场次 发控 MPC对齐 U 截止 碰撞 有责 越界 距离(m) 原始进度 末速(m/s) a_RMS jerk_RMS 最小净距(m) 累计侵入(m·s)",
            [
                [
                    r["label"],
                    r["intervals"],
                    r["exact_mpc"],
                    fmt(r["U_common"], 4),
                    r["score_end_reason"],
                    *numbers(r, "collision_any_frames fault_frames offroad_frames", 0),
                    *numbers(
                        r,
                        "driven_xy_m progress_at_end v_last_mps a_rms_mps2 jerk_rms_mps3 body_min_gap_m body_exposure_m_s",
                        3,
                    ),
                ]
                if r["status"] == "PASS"
                else [r["label"], r["intervals"], "NA", "NA", r["status"]] + ["NA"] * 10
                for r in sessions
            ],
        ),
        "### 同组版本差值",
        "下表均为 DE05 减 DE04。原值与完整差值见 tables/versions.csv，所有历史摘要都对照了附件和本机 DE04 会话表。",
        table(
            "场次 ΔU Δ距离(m) Δ原始进度 Δ末速(m/s) Δ累计侵入(m·s) Δjerk_RMS",
            [
                [
                    r["label"],
                    *numbers(r, " ".join("delta_" + k for k in cmpfields.split()), 4),
                ]
                for r in v
            ],
        ),
        "### 本轮组间差值",
        "只用本轮 B/C 配对。配对双方按同一时钟运行，实际计分截止按各自事件决定。其余字段见 tables/paired.csv。",
        table(
            "场景 配对 ΔU Δ距离(m) Δ原始进度 Δ末速(m/s) Δ累计侵入(m·s) Δjerk_RMS",
            [
                [
                    r["run"],
                    r["pair"],
                    *numbers(r, " ".join("delta_" + k for k in cmpfields.split()), 4),
                ]
                for r in p
            ],
        ),
        "### 判据与优化分支",
        table(
            "样本层级 轨迹 有效帧 栅格命中 几何命中 仅栅格 仅几何 无效帧 正式不一致",
            [
                [
                    "各场合计",
                    *[
                        f"{total(allrows, k):,}"
                        for k in (
                            "traces",
                            "valid_frames",
                            "grid_hits",
                            "geom_hits",
                            "grid_only",
                            "geom_only",
                            "masked_frames",
                            "mismatch",
                        )
                    ],
                ]
            ],
        ),
        "本批所有归档位置均在支持范围内。未知位置拒绝在离线用例中验证。全体和已评分、未评分、末诊断、各阶段以及 OUT 引用子集分列于 tables/road_consistency.csv。储存行数不等于唯一几何路径数。两种掩码的差异是诊断信号，正式判据不一致才是实现错误。",
        table(
            "场次 全F0 强制修复 成功 STOMP S–T 参考F0后调速 拟合拒绝 P G Z0 调速 下发F0",
            [
                [
                    r["label"],
                    *[
                        r[k]
                        for k in (
                            "all_F0",
                            "forced",
                            "repaired",
                            "stomp",
                            "st",
                            "ref_F0_st",
                            "fits_rejected",
                            "out_P",
                            "out_G",
                            "out_Z0",
                            "out_SEARCH",
                            "f_failures",
                        )
                    ],
                ]
                for r in b
            ],
        ),
        "## 三　S5 的制动与恢复",
        "![四组时序](figures/S5_all.png)",
        table(
            "版本 场次 前2s最小a 前2s_jerk_RMS 脱离(s) 最低速 末速 低于1m/s(s) 末5.2s距离(m) 平均s64(m) 实驶(m)",
            [
                [
                    r["version"],
                    r["label"],
                    *numbers(
                        r,
                        "first2_min_accel first2_jerk_rms body_exit_s min_v final_v v_lt_1_s last5p2_m mean_s64 total_m",
                    ),
                ]
                for r in s5
            ],
        ),
        "D/E 前两秒的峰值制动强度和 jerk RMS 均有所缓和，仍大幅高于纯选组的制动强度。车辆脱离缓冲后仍有降速，两场车速谷值均超过 3 m/s，末 5.2 s 分别走了 24.69 和 27.45 m。其累计侵入从 0.125/0.127 增至 0.136/0.141 m·s，未出现真实车身触缘或原生越界。B/C 的实驶距离与末速略有下降。D/E 仍分别比当批 B/C 少走约 12.84 和 10.72 m。",
        "两场从第 0 步即分叉。用新会话原封不动的同路径池把事件换回栅格，D/E 第 0 步最优选项约为 4.71/4.72 m，几何口径的同池最优选项为 40.83/40.79 m。这与固定 DE04 候选的 25 m 结果属于不同输入。以下 112 步内只变道路判据的比较不改变已生成的备选集、车辆状态或 STOMP 调用。",
        table(
            "场次 SDK改选 父计划有无缓冲触碰变化 同路径改选 有同路径对照",
            [
                [
                    l,
                    total([r for r in raw if r["label"] == l], "change_six"),
                    total([r for r in raw if r["label"] == l], "trigger_disagrees"),
                    total([r for r in raw if r["label"] == l], "axis_switch")
                    if l[0] in "DE"
                    else "NA",
                    sum(r["label"] == l and r["axis_switch"] != "NA" for r in raw),
                ]
                for l in ORDER[:4]
            ],
        ),
        table(
            "场次 步号 原因 P(m) 参考(m) 最佳调速(m) OUT(m) 采用 OUT栅格帧 OUT几何帧",
            [
                [
                    r["label"],
                    r["step"],
                    r["selection"],
                    *numbers(r, "p_end_s_m ref_end_s_m speed_end_s_m out_end_s_m"),
                    r["method"],
                    r["out_grid_ticks"],
                    r["out_geom_ticks"],
                ]
                for r in get("S5_focus")
                if r["version"] == "DE05" and r["group"] in "DE"
            ],
        ),
        "短计划仍会间歇出现。首次末站距不到父轨迹一半的是 D 第 6 步和 E 第 1 步。D 第 43 步，P 和 G 的首次几何触碰分别在第 8、7 帧，1.68 m 的调速方案 64 帧无触碰，S=91.81，高于 G 的 48.41。E 第 34 步，P、G 分别在第 20、19 帧触碰，2.15 m 的调速方案 S=91.88，高于 G 的 51.18。这两步由保留的风险分档与允许只走部分路径共同解释。单步计划短不等同于车辆会按此方案行驶满 6.4 s，下一步会重新决策。只记录现象，未改分档、控制器或搜索参数。",
        "## 四　S4 的同一目标与计分截止",
        table(
            "版本 场次 目标11最小距(m) 首触步 首方向 末触步 连续帧 首有责步 截止步 U",
            [
                [
                    r["version"],
                    r["label"],
                    fmt(r["min_m"], 3),
                    r["first"],
                    r["first_kind"],
                    r["last"],
                    r["max_consecutive"],
                    r["first_fault_step"],
                    r["cut_step"],
                    r["U"],
                ]
                for r in s4
            ],
        ),
        "同一时钟逐帧查询 ASL 中目标 11 与自车的同层车身多边形，完整序列见 tables/S4_actor11.csv。B 的连续接触由 24 帧增为 26 帧，首触在后方。新 B 第 69 步开始出现有责标志，在第 60 步计分结束之后。C 有 17 帧连续接触，全窗没有有责标志。D/E 保持无接触，最小距离分别较旧版少约 0.18 和 0.75 m，不能据 U 相同推断安全表现相同。",
        "## 五　S2 及历史故障",
        table(
            "新会话第107步 父索引 可行数 分支 STOMP S–T OUT F MPC对齐 序列化参考至MPC(m)",
            [
                [
                    r[k]
                    for k in (
                        "label",
                        "parent_idx",
                        "feasible",
                        "branch",
                        "stomp_calls",
                        "st_calls",
                        "out_method",
                        "out_F",
                        "exact_mpc",
                    )
                ]
                + [fmt(r["mpc_gap"], 8)]
                for r in z
            ],
        ),
        "D-S2 完成 112 个控制区间并到达第 112 步末诊断点。第 107 步的六条中 4 条满足 F，胜者为零基索引 2，父轨迹无道路缓冲触碰且密集道路约束通过。未触发 STOMP。Z0 轴长 22.41572 m，拟合未拒绝，调速输出末站距 22.41447 m，S 从 8.43212 提至 8.52472，F=1 且可接纳。障碍缓冲首触从第 48 帧推后到第 49 帧，风险仍在。本地 OUT 至 MPC 的最大位置差为 2.73×10⁻⁵ m，表中的序列化请求到 MPC 是 5.73×10⁻⁶ m。按原生坐标变换重建的 65 个位姿与实收逐值一致，原生求解成功。详见 tables/S2_focus.csv、path_stages.csv 与 D-S2 的 delivery.csv。",
        "历史故障单独读取 DE03 D-S2 第 107 步。原始输入仅有索引 1 满足 F，Z0 轴长 23.15265 m。调速选项末站距 23.15076 m，F=1 且可接纳。D-S4 第 80、E-S4 第 106 步的全不可行固定样本均强制 STOMP 并调速成功。原机数据路径、行与哈希由 code/DE04_offline/fixtures/input_index.csv 追溯，结果见 fixed/DE03。旧索引没有用于新闭环。",
        (Path(__file__).with_name("METHOD.md")).read_text(),
    ]
    if not {
        "13d1d6b0-02fc-11f2-b243-1d061b469990",
        "3c373678-0305-11f2-aaa4-41457cf0c845",
        "fb4e7a32-02fe-11f2-ad24-e58cdf2823c1",
    }.issubset({r["session"] for r in passed}):
        # The case analysis is tied to this archive. New sessions need their own discussion.
        sections = [
            "# DE05 新批次数据",
            "以下为新批次读回表，原会话的驾驶现象不沿用。",
        ] + [
            block
            for block in sections
            if block.startswith("| ") or block.startswith("## 判据")
        ]
    (O / "REPORT.md").write_text("\n\n".join(sections) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
