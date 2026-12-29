"""Build a human-readable local appendix from completed and paired data only."""

import sys
from pathlib import Path

from .review import by_label, read


def fmt(v, n=2):
    return "—" if v == "NA" else f"{float(v):.{n}f}"


def table(header, values):
    grid = [
        "| " + " | ".join(map(str, r)) + " |"
        for r in [header, ["---"] * len(header), *values]
    ]
    return "\n".join(grid) + "\n"


def build(root):
    lines = ["# B02 分场证据\n"]
    order = [g + "-" + r for r in ("S2", "S4", "S5", "S1c", "S3") for g in "ABC"] + [
        "shadow-S2"
    ]

    def lookup(stem):
        return {z["label"]: z for z in read(root, stem)}

    results = lookup("outcomes")
    costs = lookup("costs")
    summary = lookup("review_summary")
    risk = lookup("risk_summary")
    first = lookup("first_inputs")
    faults = lookup("exposure")
    ttc = by_label(root, "ttc")
    errs = by_label(root, "matched_windows")
    active = [k for k in order if k in risk]
    lines.extend(
        [
            "## 共同窗与实际事件\n",
            "从首决策计时，t* 为预定共同终点。得分只使用官方内部窗。方向列是共同窗接触帧数，接触按目标连续合并。有责分首次与全程曾出现的前向或侧向接触。\n",
        ]
    )
    values = []
    for label in order:
        o = results[label]
        p = faults[label]
        times = [
            (int(o[k]) - int(o["first_decision_us"])) / 1e6
            for k in ("evaluation_end_us", "score_end_us")
        ]
        directions = "/".join(
            str(int(float(o["collision_" + k + "_frames"])))
            for k in ("front", "lateral", "rear")
        )
        values.append(
            [
                label,
                fmt(times[0], 1),
                fmt(times[1], 1),
                o["score_end_reason"],
                fmt(o["U_common"], 3),
                directions,
                p["contact_episodes"],
                p["fault_at_onset"] + "/" + p["fault_ever"],
                int(float(o["offroad_frames"])),
                p["any_or_off_blocks"],
                p["fault_or_off_blocks"],
            ]
        )
    lines.append(
        table(
            [
                "会话",
                "t* s",
                "计分止 s",
                "原因",
                "U",
                "前/侧/后帧",
                "接触起数",
                "首责/曾责",
                "路外帧",
                "碰撞或路外段",
                "曾有责或路外段",
            ],
            values,
        )
    )
    lines.extend(
        [
            "## 路线、运动与控制\n",
            "进度使用官方分母，内部进度单列。投影净增与真 rig 里程单位为 m。纵向加速度、jerk 和前轮转角速率 RMS 单位依次为 m/s²、m/s³、rad/s。末列为共同窗 MPC 求解失败次数。\n",
        ]
    )
    values = []
    for k in order:
        o = results[k]
        values.append(
            [k]
            + [
                fmt(o[c], 3)
                for c in (
                    "progress_scored",
                    "progress_at_end",
                    "net_along_gt_m",
                    "driven_xy_m",
                    "a_rms_mps2",
                    "jerk_rms_mps3",
                    "steer_rate_rms_rad_s",
                    "tracking_rmse_m",
                )
            ]
            + [o["progress_na_controls"], o["mpc_failed"]]
        )
    lines.append(
        table(
            [
                "会话",
                "内部进度",
                "末端进度",
                "投影净增",
                "里程",
                "加速度",
                "jerk",
                "转角速率",
                "跟踪 RMSE m",
                "导航缺项",
                "求解失败",
            ],
            values,
        )
    )
    lines.append("## 暴露与规划误差\n")
    lines.append(
        "TTC 为 A 的 XY 平移代理，列出首触前和全窗有效区间低于 1.5 秒的时长。误差用完整 6.4 秒支持的相同起点。单位为秒和米。— 表示缺少适用样本。\n"
    )
    values = []
    for k in order:
        h = {r["stage"]: r for r in ttc[k]}
        e = {r["horizon_s"]: r for r in errs[k]}
        long = e["6.4"]
        values.append(
            [
                k,
                fmt(h["before_first_contact"]["min_sample_s"]),
                h["before_first_contact"]["below_s"],
                h["full"]["below_s"],
                h["full"]["valid_s"],
                h["full"]["unknown_s"],
                long["matched_n"],
                fmt(long["matched_t0_mean_m"]),
                fmt(e["1.0"]["matched_ADE_m"]),
                fmt(long["matched_ADE_m"]),
                fmt(long["matched_FDE_m"]),
                fmt(long["matched_displacement_ADE_m"]),
            ]
        )
    lines.append(
        table(
            [
                "会话",
                "首触前最小 TTC",
                "首触前低 TTC",
                "全窗低 TTC",
                "有效",
                "未知",
                "起点",
                "起点偏差",
                "1 s ADE",
                "6.4 s ADE",
                "6.4 s FDE",
                "相对位移 ADE",
            ],
            values,
        )
    )
    lines.append("## 实际交接与缓存\n")
    lines.append(
        "建议与改选只计发控区间。可区分指实际改选且 MPC 参考与 Edge 原选最大位置差超过 1 毫米。误差给全场最大值。缓存假设项固定当前候选并将上一缓存换成实际下发轨迹，统计原选会发生改变的节点数，含末节点。\n"
    )
    values = []
    for k in active:
        s = summary[k]
        values.append(
            [
                k,
                s["observations"],
                s["nodes"],
                s["intervals"],
                s["proposals"],
                s["issued"],
                s["distinct_from_edge_m_gt_1mm"],
                fmt(float(s["mpc_vs_sdk_m"]) * 1e3, 4),
                f"{float(s['mpc_vs_sdk_rad']):.3g}",
                fmt(float(s["mpc_vs_request_m"]) * 1e3, 4),
                s["solved"],
                s["hypothetical_cache_changes"],
            ]
        )
    lines.append(
        table(
            [
                "会话",
                "观测",
                "节点",
                "区间",
                "建议",
                "改选",
                "可区分",
                "SDK mm",
                "SDK rad",
                "请求 mm",
                "求解成功",
                "缓存假设",
            ],
            values,
        )
    )
    lines.extend(
        [
            "## 同状态计划风险\n",
            "排除末节点。每格按 Edge 原选 / B 获选 / 同状态记录未来重排顺序。各列仍使用相同的六条轨迹。障碍三列使用记录交通，记录未来重排只作封存后诊断。\n",
        ]
    )
    values = []
    for label in active:
        r = risk[label]

        def three(col):
            return "/".join(r[name + "_" + col] for name in ("edge", "b", "oracle"))

        values.append(
            [label, r["intervals"]]
            + [
                three(col)
                for col in ("halo", "raw", "native", "road", "road_raw", "offroad")
            ]
            + [r["misses"], r["extra"], r["gap"], r["b_ne_oracle"]]
        )
    lines.append(
        table(
            [
                "会话",
                "区间",
                "障碍 0.5 m",
                "原始重叠",
                "原生接触",
                "路缘 0.5 m",
                "路缘重叠",
                "原生路外",
                "全窗漏报",
                "多报",
                "可选更低障碍风险",
                "重排不同",
            ],
            values,
        )
    )
    lines.append(
        "图外入图为当前整框在外且外推后触图的目标次数。全风险与全清分别看六条均触发或均未触发障碍或路缘。清仅代表这里的判据未命中。\n"
    )
    lines.append(
        table(
            [
                "会话",
                "新 ID",
                "重现",
                "单帧目标",
                "整框在外",
                "外推入图",
                "预测六条障碍",
                "记录六条障碍",
                "预测全风险",
                "预测全清",
                "记录全清",
                "原生全清",
            ],
            [
                [k]
                + [
                    risk[k][name]
                    for name in (
                        "new",
                        "returned",
                        "single",
                        "box_out",
                        "enter",
                        "cv_all_obs",
                        "ref_all_obs",
                        "cv_all_risk",
                        "predicted_clear_six",
                        "recorded_clear_six",
                        "native_clear_six",
                    )
                ]
                for k in active
            ],
        )
    )
    lines.append("## 硬件与阶段耗时\n")
    lines.append(
        "每场为 3090 Ti 单卡运行。P50/P95 单位 ms。请求至命令包含 driver、选轨和控制 RPC。driver 含模型。整场秒数用 Compose 墙钟，A 含原始长尾驾驶。整卡峰值以约 1 秒采样，MB 按本机普通文件逻辑字节数统计。\n"
    )

    def timing(row, key):
        return "/".join(fmt(row[key + "_p" + p + "_ms"], 2) for p in ("50", "95"))

    lines.append(
        table(
            [
                "会话",
                "模型",
                "驾驶 RPC",
                "控制 RPC",
                "请求至命令",
                "整场 s",
                "峰值 MiB",
                "作业 MB",
            ],
            [
                [k]
                + [
                    timing(costs[k], f)
                    for f in ("model", "driver", "ctrl_rpc", "request_to_cmd")
                ]
                + [
                    fmt(costs[k]["compose_s"], 1),
                    fmt(costs[k]["gpu_used_peak_MiB"], 0),
                    fmt(costs[k]["job_MB"], 1),
                ]
                for k in order
            ],
        )
    )
    lines.append(
        "以下仍为非末节点 P50/P95。外推查询评分与快照写入均包含在选轨钩子内。末步诊断为单次耗时。详细包含关系见 [TABLES.md](TABLES.md)。\n"
    )
    lines.append(
        table(
            [
                "会话",
                "整理观测",
                "观测写入",
                "外推查询评分",
                "计划写入",
                "选轨钩子",
                "MPC 求解",
                "末步选轨钩子",
                "启动器总秒",
            ],
            [
                [k]
                + [
                    timing(costs[k], f)
                    for f in (
                        "observation",
                        "observation_write",
                        "query_score",
                        "evidence",
                        "hook",
                        "solve",
                    )
                ]
                + [fmt(costs[k]["terminal_hook_ms"]), fmt(costs[k]["launcher_s"])]
                for k in active
            ],
        )
    )
    lines.append("## 首决策的可复现性\n")
    lines.append(
        "每场只在首决策对照同场 A 的原始数组，1 为逐字节相等。完整哈希见 first_inputs.csv。表中无分叉后跨会话候选下标比较。\n"
    )
    lines.append(
        table(
            [
                "会话",
                "传入种子",
                "实测种子",
                "模型输入",
                "CPU RNG",
                "CUDA RNG",
                "相同候选数 / 6",
            ],
            [
                [k]
                + [
                    first[k][field]
                    for field in (
                        "request",
                        "seed",
                        "inputs_sha_matches_A",
                        "cpu_rng_sha_matches_A",
                        "cuda_rng_sha_matches_A",
                        "same_candidates_A",
                    )
                ]
                for k in order
            ],
        )
    )
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
