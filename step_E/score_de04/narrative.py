"""Generate the DE04 result narrative from the frozen evidence tables."""

from report import fmt, ave, total, values
from verify import rows


def document(root, results, stats, details):
    sessions, steps, stages, trade = results
    summary, hist, pairs, port = stats
    out = []
    line = out.append

    def table(header, data):
        line("| " + " | ".join(header.split()) + " |")
        line("|" + "---|" * len(header.split()))
        for seq in data:
            line("| " + " | ".join(map(str, seq)) + " |")
        line("")

    def figure(name, caption):
        line(f"![{caption}](figures/{name}.png)\n")

    def mark(x):
        return "是" if float(x) else "否"

    success = [v for v in sessions if v["status"] == "PASS"]
    by = {r["label"]: r for r in success}
    count = total(success, "intervals")
    forced = [v for v in stages if v["repair_only"]]
    attempts = rows(root / "tables/attempts.csv")
    line("# DE04　S v2 评分与两阶段轨迹优化\n")
    line(
        f"原生开发小批完成 {len(success)}/20 场，保留 {len(attempts)} 次启动记录。通过封存检查的 {count} 次发控中，{total(success, 'exact_mpc')} 次 MPC 实际入口与 OUT 对应的原生请求逐点相同。"
        f"技术验收与驾驶质量分开记录。无有效输出 {total(summary, 'no_output')} 场。全不可行强制修复 {len(forced)} 次，{total(forced, 'F_recovered')} 次恢复到 F=1。\n"
    )
    if len(success) == 20:
        line(
            "**主要发现**　两组优化方法在 S4 均未发生纯选择组观察到的后部接触。四组在 S4 的 U 都是 1，第 1 节回溯了触发计分截断的时刻。S5 的四次驾驶均未记录官方越界，但优化后的实际行驶距离明显缩短。两项配对都要同时看进度、舒适性和接触记录。\n"
        )
        for opt, base in [("D", "B"), ("E", "C")]:
            a, b = by[opt + "-S5"], by[base + "-S5"]
            line(
                f"- S5 的 {base} 和 {opt} 分别行驶 {fmt(b['driven_xy_m'], 2)} m 和 {fmt(a['driven_xy_m'], 2)} m。首次离开 0.5 m 规划缓冲层分别用时 {fmt(b['body_halo_first_clear_s'], 1)} s 和 {fmt(a['body_halo_first_clear_s'], 1)} s。加加速度 RMS 分别为 {fmt(b['jerk_rms_mps3'], 2)} 和 {fmt(a['jerk_rms_mps3'], 2)} m/s³。"
            )
        line("")
    line("## 1　同条件小批\n")
    line(
        "每个组分别使用相同五个场景、实际非零种子、资产、预热、原生模型与截止时钟，独立启动和推理。B、D 从最近 21 个已提交帧外推，C、E 使用记录的非自车未来。表中 U 是统一时窗的官方分数。进度为有效终点的原始比例，可能超过 1。场景均值等权，未完成不填零。碰撞、全窗前部或侧部标志、官方计分保留帧内的有责标志及全窗越界均按场景计。\n"
    )
    table(
        "组 完成 U均值 原始碰撞 全窗前/侧 计分有责 越界 进度均值 加速度RMS 加加速度RMS 规划均值ms 逐场P95均值ms",
        [
            [
                r["group"],
                str(r["completed"]) + "/5",
                fmt(r["U_common"]),
                r["collision_any"],
                r["fault"],
                r["official_fault"],
                r["offroad"],
                fmt(r["progress_at_end"]),
                fmt(r["a_rms_mps2"], 2),
                fmt(r["jerk_rms_mps3"], 2),
                fmt(r["planning_ms"], 1),
                fmt(r["planning_p95_ms"], 1),
            ]
            for r in summary
        ],
    )
    table(
        "差值 配对数 U差 进度差 加加速度RMS差 规划ms差 U提高 U降低",
        [
            [
                r["pair"],
                r["n"],
                fmt(r["delta_U_common"]),
                fmt(r["delta_progress_at_end"]),
                fmt(r["delta_jerk_rms_mps3"], 3),
                fmt(r["delta_planning_ms"], 1),
                r["u_wins"],
                r["u_losses"],
            ]
            for r in port
        ],
    )
    line(
        "配对差均为前组减后组，仅纳入两侧均验收完成的场景。规划时间为快照、六选一、按需优化和参考准备之和，不含 Edge、证据写入与 MPC。完整链路、观测开销和各分位数见各场 costs.csv 与 [汇总](tables/sessions.csv)。加速度与加加速度采用控制器状态，单位分别为 m/s² 和 m/s³。\n"
    )
    for g in "DE":
        cases = [s for s in success if s["group"] == g]
        if cases:
            line(
                f"{g} 组有 {total(cases, 'control_over_100ms')}/{total(cases, 'intervals')} 次规划超过 100 ms。"
            )
    line("同步仿真允许墙钟耗时超过控制周期，本次未证明可按 10 Hz 实时部署。\n")
    figure("overview", "同场景对照")
    table(
        "场景 U 碰撞 越界 进度 位移m 末速m/s 加加速度RMS 规划P95ms STOMP 发控",
        [
            [
                s["label"],
                fmt(s["U_common"]),
                mark(s["collision_any"]),
                mark(s["offroad"]),
                fmt(s["progress_at_end"]),
                fmt(s["driven_xy_m"], 2),
                fmt(s["v_last_mps"], 2),
                fmt(s["jerk_rms_mps3"], 2),
                fmt(s["planning_p95_ms"], 1),
                s["stomp_calls"],
                s["intervals"],
            ]
            for s in sorted(success, key=lambda s: s["label"])
        ],
    )
    line("### 官方计分与全窗实际接触\n")
    line(
        "统一的外部截止点由场景时钟预先确定。官方 U 内部还在首次碰撞、越界或参考距离达到 4 m 时截断，并保留触发帧。后部接触本身不计前部或侧部标志。进度达到 0.8 时进度分已饱和。源码见 [score.py](code/bridge/step_A/a_pilot/score.py) 的 score 与事件截断逻辑（17–21、69–89 行）。同一目标连续接触只合并为一段，方向改变不拆分事故。\n"
    )
    contacts = rows(root / "tables/contacts.csv")
    if contacts:
        table(
            "场景 目标 连续步 首接触 采样帧 首次前/侧步 内部末步 计分前/侧 U",
            [
                [
                    r["label"],
                    r["actor"],
                    r["first_step"] + "–" + r["last_step"],
                    r["first_kind"],
                    r["samples"],
                    r["first_fault_step"],
                    r["score_end_step"],
                    r["fault_in_score"],
                    fmt(r["U"]),
                ]
                for r in contacts
            ],
        )
        line(
            "各段明细见 [按目标连续接触](tables/contacts.csv)。前部和侧部是冻结指标中的方位标志，不能从持续接触后的方位变化推断新的责任事故。\n"
        )
    line("### 逐场恶化与覆盖\n")
    for r in port:
        rows0 = [z for z in pairs if z["pair"] == r["pair"] and z["supported"]]
        line(f"**{r['pair']}**　配对范围 {r['runs'].replace('|', '、')}。")
        for name, key, sign in [
            ("U 降低", "U_common", -1),
            ("进度降低", "progress_at_end", -1),
            ("加加速度 RMS 升高", "jerk_rms_mps3", 1),
            ("碰撞新增", "collision_any", 1),
            ("越界新增", "offroad", 1),
        ]:
            worse = [
                z["run"] + f" ({float(z['delta_' + key]):+.4f})"
                for z in rows0
                if sign * float(z["delta_" + key]) > 1.0e-9
            ]
            line(
                (
                    name + "的场景为 " + "、".join(worse)
                    if worse
                    else "没有出现" + name + "的场景"
                )
                + "。"
            )
        line("")
    for s in sessions:
        if s["status"] != "PASS":
            line(
                f"**{s['label']}**　{s['status']}。已执行 {s['intervals']} 步，未完成统一窗口，排除 U 与同场配对。\n"
            )
    line("## 2　可行性与真正下发\n")
    line(
        "下表含诊断末节点。F 列表示每个节点六条原始轨迹中通过运动学筛查的数量。全触障指六条都触及障碍缓冲层，与 F=0 分列。[仅发控节点的直方图](tables/feasible_histogram.csv) 和 [首触分布](tables/first_touch.csv) 可直接复核。\n"
    )
    table(
        "组 节点 F0 F1 F2 F3 F4 F5 F6 全触障 全触路",
        [
            [
                v["group"],
                v["n"],
                *[v["F" + str(i)] for i in range(7)],
                v["six_halo_obs"],
                v["six_halo_road"],
            ]
            for v in hist
            if v["population"] == "all_nodes"
        ],
    )
    table(
        "组 纯选 保留P 仅调速 零偏移重拟合 非零改形 改形超1cm 原P预测重叠 OUT预测重叠 真实请求改变",
        [
            [
                v[k]
                for k in [
                    "group",
                    "pure",
                    "retain",
                    "speed",
                    "zero_refit",
                    "reshape",
                    "issued_nonzero_1cm",
                    "p_raw",
                    "out_raw",
                    "controlled_change",
                ]
            ]
            for v in summary
        ],
    )
    line(
        "仅调速指使用零偏移轴的 SEARCH，重拟合本身也可能产生微小几何差。非零改形按实际下发且偏移系数非零计，另列最大横移超过 1 cm 的子集。原 P 与 OUT 的预测重叠使用未膨胀栅格，按发生重叠的决策数计。实际原生碰撞另见第一节。\n"
    )
    table(
        "组 调用STOMP 返回系数 几何可行 进入调速 优化合格 优化胜出 实际下发 强制修复 修复路径通过 最终F恢复",
        [
            [
                v[k]
                for k in [
                    "group",
                    "stomp",
                    "returned",
                    "path_feasible",
                    "st",
                    "option_ok",
                    "adopted",
                    "issued_optimized",
                    "forced",
                    "forced_geometry",
                    "forced_restored",
                ]
            ]
            for v in summary
            if v["group"] in "DE"
        ],
    )
    for v in summary:
        if v["group"] in "DE":
            line(
                f"{v['group']} 组全不可行后的几何通过率 {fmt(v['forced_path_rate'])}，最终 F 恢复率 {fmt(v['forced_restore_rate'])}。"
            )
        else:
            line(
                f"{v['group']} 组有 {v['F0_control']} 个全不可行发控节点。沿用纯选择规则保留最高分父计划。"
            )
    line(
        "\n几何可行按 R2.7 最终选中试验的 feasible 计。路径产生、静态检查、原速度下 F、调速、接纳及实际下发分别追踪。[分阶段明细](tables/path_stages.csv) 中 F_recovered 对所有步骤表示输出 F，恢复率只统计 repair_only。F=1 并不保证无碰撞。\n"
    )
    reasons = rows(root / "tables/reasons.csv")
    for g in "DE":
        for role in ["P", "G", "Z0", "SEARCH", "decision"]:
            bucket = {}
            for a in reasons:
                if a["group"] == g and a["role"] == role:
                    bucket[a["reason"]] = bucket.get(a["reason"], 0) + int(a["count"])
            line(
                f"- {g} / {role}　"
                + "，".join(
                    f"{k} {v}" for k, v in sorted(bucket.items(), key=lambda p: -p[1])
                )
            )
    line(
        "\nG 与 Z0 是改形分支和零偏移分支按原时序的参照。SEARCH 统计完整查询的速度方案，含未采用方案。eligible 表示满足接纳门槛，decision 记录两级比较的最后理由。硬条件包括完整已知、F、速度边界、单调性、道路前缀、禁止新引入原始障碍重叠。G 的原始速度时序未过 F 时，只要几何有效仍进入调速。\n"
    )
    line("## 3　S5、S4 与代价\n")
    for label in ("B-S5", "D-S5", "C-S5", "E-S5", "B-S4", "D-S4", "C-S4", "E-S4"):
        if label not in by:
            continue
        s = by[label]
        line(
            f"- {label}　整车至路缘最小有符号净距 {fmt(s['body_min_gap_m'], 3)} m，进入 0.5 m 缓冲 {s['body_halo_episodes']} 段，恢复 {s['body_halo_recovered']} 段。首次恢复用时 {fmt(s['body_halo_first_clear_s'], 1)} s。官方越界 {s['offroad_episodes']} 段，恢复 {s['offroad_recovered']} 段。原始接触按目标连续合并 {s['raw_contacts']} 段。"
        )
    line(
        "\n实际恢复从首个满足条件的样本到首次清除，持续到末节点按右删失。NA 包含未发生和观察窗内未清除两种情形，[恢复表](tables/recovery.csv) 区分起点已在层内、再次进入和删失。本方法把道路净距截在 2 m，图上持续 2 m 表示至少 2 m。路缘线不能单独判别整车已跨到道路外侧，官方越界标志与整车代理分别报告。\n"
    )
    figure("S5_actual", "S5 实际执行")
    actor = rows(root / "tables/S4_actor11.csv")
    line(
        "S4 按同一物理目标 11 追踪，避免最近后车身份随行驶状态改变。间距为原生评价车身多边形的水平距离，逐帧验证高度重合。接触期间距离为零。完整数据见 [S4 目标 11](tables/S4_actor11.csv)。\n"
    )
    blocks = [[r for r in actor if r["label"] == g + "-S4"] for g in "BCDE"]
    table(
        "组 最小间距m 首个最小值步 接触帧",
        [
            [
                block[0]["label"],
                fmt(min(values(block, "gap_m")), 3),
                min(block, key=lambda r: float(r["gap_m"]))["step"],
                total(block, "contact"),
            ]
            for block in blocks
            if block
        ],
    )
    figure("S4_actual", "S4 实际执行")
    for g in "DE":
        label = g + "-S5"
        ts = [v for v in trade if v["label"] == label]
        if ts:
            line(
                f"{label} 实际采用的 {len(ts)} 个非 P 方案中，{total(ts, 'short_half')} 个 6.4 s 末站距不到父计划的一半。平均计划末站距从 {fmt(ave(ts, 'P_end_s'), 2)} m 变为 {fmt(ave(ts, 'OUT_end_s'), 2)} m。"
                f"计划道路累计侵入平均变动 {fmt(ave(ts, 'delta_integral_r_m_sec'))} m·s，舒适分平均变动 {fmt(ave(ts, 'delta_comfort'))}。\n"
            )
    line(
        "S v2 在道路触碰档内只用风险定 S，清除触碰还可以跨到完全无触碰档。S–T 允许在时域内只走部分路径。因而降低速度也能推迟或消除触碰。短计划与实际低进度同时出现，不能从这里断言单一权重造成了全部差异。\n"
    )
    figure("S5_plans", "S5 每个决策的计划")
    small = sorted(
        [r for r in trade if r["small_gain_large_loss"]],
        key=lambda r: r["delta_comfort"],
    )
    line(
        f"**小收益与舒适损失**　采用透明的事后筛选，要求 P 的道路累计侵入为正、减少量介于 0 和 0.02 m·s（含端点）、计划舒适分下降至少 0.10。此标记只用于展示，不参与评分、选轨或验收。新闭环共 {len(small)} 条，其中 {sum(int(a['p_eligible']) for a in small)} 条 P 本来可以下发。所有改选中另有 {total(trade, 'road_area_worse')} 条道路累计侵入增加、{total(trade, 'road_peak_worse')} 条峰值增加。\n"
    )
    table(
        "场景 步 P合格 侵入减少m·s 舒适变化 分数变化",
        [
            [
                v["label"],
                v["step"],
                v["p_eligible"],
                fmt(-v["delta_integral_r_m_sec"], 5),
                fmt(v["delta_comfort"]),
                fmt(v["delta_S"]),
            ]
            for v in small[:12]
        ],
    )
    line(
        "完整的 [小改善样例](tables/small_gain_large_loss.csv) 和 [所有优化胜出记录](tables/tradeoffs.csv) 使用 OUT−P。F 不通过的父计划不能视为另一种可执行选择。\n"
    )

    line("## 4　历史固定重排和四帧重新搜索\n")
    before = rows(root / "fixed/de03_v2.csv")
    changes = sum(a["old"] != a["new"] for a in before)
    switched = [r for r in details if r["old"] == "P" and r["new"] == "T"]
    line(
        f"DE03 原机保留的 {len(before)} 个已观测节点中改选父计划 {changes} 次。D-S2 历史首轮在第 107 步中断，该步用故障前已封存的真实候选和环境，不补齐未到达的后缀。历史节点包括末诊断和故障节点，与本轮实际发控数口径不同。S5 的 106 对固定 P/T 中，T 从 {sum(a['old'] == 'T' for a in details)} 次变为 {sum(a['new'] == 'T' for a in details)} 次，已覆盖原来未采用的 102 条 T。改选 P→T 共 {len(switched)} 条，计划舒适分平均变化 {fmt(ave(switched, 'delta_comfort'))}，{total(switched, 'small_gain_large_loss')} 条符合上述事后筛选。\n"
    )
    line(
        "独立 E02 固定配对仅使用随包已存 P/T。1,120 对中采用 T 从 588 增至 657，P→T 96 次，T→P 27 次。S5 的 88 对 P 触路且两者均合格子集中，T 从 3 增至 82。原始输入和结果见 [参考包](reference/DE04_Score_v2/README.md)、[DE03 固定重排](fixed/de03_fixed_pairs.csv) 与 [E02 固定表](fixed/e02_fixed_pairs.csv)。\n"
    )
    focus = rows(root / "research/focus.csv")
    table(
        "历史场景 步 可行数 父索引 起始F STOMP S–T OUT 最终F P原始碰撞帧 OUT原始碰撞帧",
        [
            [
                z[k]
                for k in [
                    "label",
                    "step",
                    "F_count",
                    "winner",
                    "P_F",
                    "calls",
                    "st",
                    "method",
                    "OUT_F",
                    "P_raw_tick",
                    "OUT_raw_tick",
                ]
            ]
            for z in focus
        ],
    )
    line(
        "使用原机 C01 静态地图和当时各组封存输入。D-S2 第 45 步选择 2 号，属于允许集合。第 107 步选唯一通过 F 的 1 号。后者调速后原始栅格重叠只由第 47 帧推迟到第 48 帧，仍有风险。两个 S4 节点均触发 all_infeasible 并恢复可行。四帧的几何、候选池、接纳原因和未采用数组见 [重新搜索](research/focus.csv) 与同名 JSON/NPZ。这些历史步号没有用于分叉后的在线控制。\n"
    )
    figure("fixed_nodes", "四个历史输入的调速证据")
    line("## 5　证据边界与复现\n")
    checks = rows(root / "fixed/checks.csv")
    pilot = rows(root / "tables/pilot.csv")
    line(
        f"历史输入 Python 与 C++ 栅格净距最大差 {max(max(values(checks, k)) for k in ('obs', 'road')):.3g} m，有符号净距最大差 {max(max(values(checks, k)) for k in ('signed_o', 'signed_r')):.3g} m。新小批六候选有符号净距最大差 {max(max(values(pilot, k)) for k in ('cpp_signed_r', 'cpp_signed_o')):.3g} m。独立公式对照覆盖首触、帧数、峰值、积分、风险、F、S、Q、父计划和分支接纳。实际读回最大位置差 {max(values(success, 'max_reference_m')):.6g} m，最大转角差 {max(values(success, 'max_reference_rad')):.6g} rad。原生 MPC 入口与重建请求的直接数组比较另见各场 delivery.csv。\n"
    )
    line(
        f"共保留 {total(success, 'traces')} 条完整查询的轨迹记录，包含原始候选、P 重查、参照及未采用方案，同一计划可按数据角色重复出现。未达 64 帧的束搜索内部状态、原生相机和 ASL 保留在本机。首轮及技术异常见 [启动台账](tables/attempts.csv)。只使用 5 个开发场景，每组每场一次。相同种子不保证跨会话的候选或闭环状态完全一致，无法从小样本宣称对正式集的泛化效果。\n"
    )
    line(
        "建议优先复核 S5 中短站距带来的进度损失，分开比较必须修复和 P 本来合格时的舒适代价。若后续研究允许修改评分，应先离线对照不同取舍，再独立闭环验证。本次没有改权重、回填正式表或按驾驶质量重试。\n"
    )
    line(
        "使用 [复现说明](README.md) 从包内复核，或按 [主仓入口](code/bridge/step_E/score_de04/README.md) 在已有原生环境和原始数据的机器上复现。"
    )
    (root / "REPORT.md").write_text("\n".join(out) + "\n")
