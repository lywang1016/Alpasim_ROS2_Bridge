# B02 回传表说明

根目录 CSV 使用 UTF-8。除特别说明，时间为仿真整数微秒，距离为米，角度为弧度。`NA` 表示缺失、不适用或未定义，不能填零。首触 tick 为 1–64，对应 t 后 0.1 至 6.4 秒。首触为 0 表示整窗未触发。候选编号 k 为 0–5。

## 范围与主键

- `attempts.csv` 每次原生启动一行，保留技术退出、实测种子、首步摘要、观测和发控数量。`counted` 只标记通过技术核验的 B 接管。未完成尝试无完整 U，未进入主要表。`tests/technical/<运行目录>/` 给出失败尝试摘要、错误摘录、原文件摘要及未知几何逐点复核。
- `clocks.csv`、`coverage.csv` 每个完整会话一行。`session` 为独立 UUID，`label` 为组别加场景。A、C 取历史首次五场。A 的 63 个排除计划在 `replay_check.csv` 标记 tail。A 历史驾驶实际越过 t*，截止外控制与状态均不计入共同窗。B、C 和本次旁路实际在 t* 终止。`actual_traffic_frames` 是从首决策起的原始交通状态数，不含预热。`shadow-S2` 是独立 B 旁路，不混入 B 均值。`local_pairs.csv` 横向配对 A、B、C 每场的结局、内部截止和成本。
- 完整会话节点用 `session + step + t0_us`，候选另加 k。事件有原始时间 `ts`。跨会话按 run、资产摘要、时间范围和固定交通摘要配对。`first_inputs.csv` 比较首个模型输入、实际种子、CPU/CUDA RNG 和原序轨迹数组摘要。`inputs_sha` 对按键排序的输入哈希字典取 SHA256，`plan_k` 对该候选位置与展平旋转按列拼接的 dtype、形状和字节取摘要。`sdk_sha256` 是完整 NPZ 文件的摘要，不能单独用来判断候选相同。

## 观测、选轨与控制

- `observations.csv` 是六次完成的新会话，负步从 −20 起。`t_us=observed_through_us`，`frames` 是全场时间点队列长度。`empty` 区分有效空帧，`single/full` 是连续历史为 1/21 的目标数。`first_prediction/last_prediction` 不含当前帧。`max_pose_error` 和 `identity_mismatch` 只在原数组逐元素一致时写零。`order_asl_*` 为日志先后，`begin/ready/written` 为主机单调纳秒。
- `choices.csv` 的 edge 是原选，winner 是 S v1 获选，sent 是共同窗实际控制参考。A 的 winner 为旧 C01 记录未来离线诊断，执行 Edge。C 执行 C 选择。B 与 shadow 的 winner 来自 CV，shadow 仍发 Edge。仅新会话提供 intended，末节点 intended 和 sent 为空。`progress_issues.csv` 按共同驾驶区间列出进度缺失原因。`edge_cache.csv` 比较实存上一缓存与原选、实际发出计划。`if_previous_sent` 是固定当前六条、仅改变上一次缓存的本地重算。
- `scores.csv` 的 S/Q/F/V 和净距来自该行实际评分所用的世界。A、C 用记录未来，B、shadow 用外推未来。obs/road 分别为障碍和路缘，raw 为栅格重叠，halo 为原始净距 ≤0.5，box 为矩形几何。`native_collision/native_offroad` 是独立记录交通下原生无缓冲候选判据的首触 tick。`diagnostics.csv` 给出原生命中目标集合、首次帧及几何差异。对于 B，grid 与 native 同时存在外推世界和几何判据的差异。
- `controls.csv` 每个非末节点记录 t→t+100 ms 的指令、解算、下一真实 rig 和完成态。`mpc_vs_sdk_*` 比较原生 MPC 参考与 SDK 选中轨迹的 64 个未来点，`mpc_vs_request_*` 另含当前点。A 没有当时的控制器内部 tap，仅能核对请求与 SDK。`geometry.csv` 的 wire、估计、EGO、投影字段是坐标证据，max_pos/max_rot 指重建记录源与历史完整记录之差。`asl_frames/source_only` 按诊断点的未来支持计。
- `replay_check.csv` 是逐节点重算的最大偏差和不一致数。`prefix_checks.csv` 每会话三条，frames 为从预热到截止累计输入数，非队列长度。`review_summary.csv` 汇总观测、缓存、MPC、求解、重建和几何证据。

## 同一状态的风险

- `recorded.csv` 只在封存后计算。固定本次真实后轴、真实候选、相同路线和控制状态，将非自车未来换为平滑记录，另求一次 S v1，`oracle_idx` 是这个离线参照的结果。`b_first` 为外推障碍安全层首触，`recorded_first/recorded_raw` 为记录交通下的安全层和重叠首触。最近 ID 平局不代表全部命中。
- `risk_steps.csv` 含末节点，`risk_summary.csv` 只计发控区间。edge、b、oracle 在同一节点比较。cv/cv_raw 为外推障碍层，halo/raw/native 为记录障碍的安全层、原始重叠、原生几何，road/road_raw/offroad 为路缘代理安全层、重叠、原生计划路外。new/removed 比较 b 与 edge。misses 指 B 获选计划对所有目标均未报安全层而记录未来有命中，extra 方向相反。gap 表示获选有记录风险且参照选择能避开，gap_all_pred 表示其中预测六条都有障碍风险。all_obs 仅看障碍，all_risk 合并道路。计数为重叠预测窗口数。
- `targets.csv` 为关注目标全程和其他有风险或接触的目标行，使用所有候选与邻近目标对。x/y 为当前真实后轴系的目标中心。vx/a0 是自车初值，vx_world/vy_world 为该目标世界系估速。xy_10/30/64 为相应提前量的目标平面误差。`target_summary.csv` 的 ranges 为闭区间步号，`first_us` 是第一次报出时刻，`target_us_at_first` 是当时预计触及时刻。`consecutive_to_contact_or_end` 从首次实际接触之前或未触时最后一个发控点倒数连续命中窗口。未报时为 0。`target_changes.csv` 是按目标的漏报和新增重叠，其他目标可能同时命中。`visibility.csv` 从预热开始累计已见 ID，新进入、重现和丢失分别计。enter 表示当前完整框在图外、外推后有部分入图的目标次数，非唯一目标个数。

## 实际驾驶与成本

- `events.csv` 的 in_score 限定官方内部计分窗，完整表保留共同驾驶窗。`outcomes.csv` 中带 us、frames 的事件为完整共同窗。`U_common` 使用共同终点重算可达分母和官方聚合。A 的长日志分数见 U_native_full，其他组落盘分数见 native_at_cut。进度项、路线累计投影和真 rig 里程分开。加速度、jerk 和转角速率的 RMS 沿用 C02 完成态差分。
- `motion.csv`、`contacts.csv` 为原生车身间距、方向、连续接触。`exposure.csv` 使用 A 的连续碰撞对与碰撞或路外联合时间段，分首次有责和期间曾有责。`S5_edge.csv` 报告原生、完整矩形至路缘的距离。实际路外按官方结果。`proximity.csv` 与 `ttc.csv` 沿用 A 的平面平移凸包 TTC、5 s 截尾和 <1.5 s 暴露。缺速度等导致的未知、截尾、测得分别列出。保留全窗、首次接触前、接触外和接触中。末点没有下一个暴露区间。未提供核准的冲突区和规则绑定，PET 及相应规则标 NA。
- `plan_errors.csv`、`matched_windows.csv` 用实际控制请求转换到真值车身中心，在共同窗内比较同一时间的 GT。1/2/3/6.4 s 分别给出全部完整支持和固定 6.4 s 起点子集、起点偏差及相对位移版。`tests/<label>/additional.json` 另含 A 的导数、边界、连续性诊断。
- `costs.csv` 的 compose_s 含加载、预热、驾驶、评价、视频与退出。launcher_s 另含准备与本次执行检查，不含后续离线诊断。job_MB 为普通文件逻辑字节十进制 MB，GPU 约每秒采样整卡 MiB。`phase_costs.csv` 每个阶段只取实际控制区间并从逐步时间复核。driver 含 model，observation 是整理与入队，observation_write 是帧证据写入到摘要就绪。query_score 包含共享外推、六条查询和评分，evidence 为评分后到计划快照摘要就绪，均含在 hook 内。两项写入都不含紧接的 JSON 行写入和磁盘持久化延迟。controller 含 solve 和实际 RPC 等待。request_to_cmd 从司机 RPC 开始到控制 RPC 结束，drive_cycle 到下个司机 RPC 开始。重叠阶段不能相加。末节点耗时单列在 costs。额外离线重排、原生评价复核及缓存审查不计入驾驶延迟。

本次 S1c 的 `host_recovery` 为 True。`telemetry.py` 合并两段实测值统计 GPU，间隔见 `gap_between_samples_s`。空缺不补零、不计入采样均值，也无法排除未观测时段有更高峰值。Compose 时间从原始日志文件出生时间（秒级）到项目同伴停止，launcher 时间从独立作业目录创建到收尾，均为宿主墙钟估计。其他场次来自原启动器单调计时。进程内每步耗时仍按原有时间戳计算。

`risk_steps.csv` 和 `risk_summary.csv` 另列六条 S 完全相同、最高 S 并列、六条路缘均在 tick 1 触发、六条都触及路缘、六条均被原生预测路外及获选被原生预测路外但仍有其他不路外候选的诊断。它们没有进入线上选择。

`step_A/a_pilot/metrics.py::plans` 使用 float32 做每条计划的 ADE/FDE 及均值。`exposure.combine` 使用原精度从逐条表比对全部均值，要求完全一致。包内标准库脚本用双精度求和复核这些附加均值，考虑 float32 的归约舍入，限相对误差 4 × 2⁻²³。该数值约定只用于解包后比较 ADE/FDE 汇总，不影响得分、几何掩码、排序或控制验收。
