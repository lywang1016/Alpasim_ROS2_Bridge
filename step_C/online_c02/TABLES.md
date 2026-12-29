# 读表规则

`run` 是开发场景别名，`session` 是唯一原生会话。事件按 `session + t0_us` 或 `session + ts` 联结。`step` 和 `k` 从 0 起，首触 tick 从 1 起，0 表示 64 帧内未触发。时间戳字段是原生整数 µs。耗时另用单调时钟 ns 或差值 ms。距离 m、速度 m/s、角度 rad、加速度 m/s²。`NA` 表示不可用或不适用。无事件时事件时间为 NA。空的 issue 字段表示无问题。

## 覆盖与同一性

- `clocks.csv` 给出文件末时刻、原始渲染起点、强制 GT、首决策、未裁末决策、录制范围末点、共同截止与实际终点。`tail` 是原计划中不满足 64 帧的节点数。`actual_tail_nodes` 在 coverage.csv 中表示实际记录的此类请求。`actual_traffic_frames` 从首决策计，含首决策及末状态。`requested_seed` 是 A 请求的参数，`actual_seed` 是线上实现值。
- `coverage.csv` 的主要驾驶分母是 `effective_intervals`。R1 和 shadow 全部保留，只排除在配对均值之外。`outcome` 反映共同窗内是否出现真实事件。技术失败、导航不足和候选全风险与实际碰撞相互独立。道路代理的查询已知不代表存在完整路面真值。
- `tracks.csv` 保留五个独立场景原生 ID 及排序映射。`wide_spacings.csv` 列出相邻原生轨迹点相隔超过 250 ms 的观察项，这个阈值只用来列出较稀的样本，不参与规划或评分。
- `geometry.csv`、`replay_check.csv` 的 history 对应 A。`asl_frames` 是本次查询 64 个未来时刻中该场日志实际覆盖的数量。其余由独立 USDZ 重建并与全长固定交通核验。历史 tail 只有时钟验证，不选轨。`target_slots` 是跨时间对象框次数，`partial` 和 `degenerate` 是几何诊断计数，不能直接当作缺帧。`raw_flips`、`halo_flips` 分别为零净距与不大于 0.5 m 判定的逐点差异。`tests/fork.csv` 是改变真 rig 的独立坐标试验。
- `matching.csv` 比较首步六类输入哈希、随机状态、候选及后续最大位姿差。`first_actual_ctrl_diff` 是不同闭环间命令向量差大于 10⁻⁶ 的首步。它混合了驾驶策略及随机差异。`mpc_forks.csv` 才是从同一会话的同一 MPC 前缀切换原选与 C 所选后的首条命令。`actual_replay_err` 取前缀和实际发控支路的最大绝对差。

## 选轨和执行

- `choices.csv` 每决策一行，`edge`、`winner`、`sent` 分别为原选、S v1 结果和共同窗实际送控编号。历史 A 的 winner 离线计算，未插入原生闭环。`terminal=True` 仅诊断。`sha256` 是新会话封存结果，`sdk_sha256` 是原始候选归档，`proposal_hash` 在末节点也可用于诊断，不等于下发证明。`v0/delta0/a0` 是选择时可见的速度和完成态。
- `scores.csv` 每决策六行。`F`、`V` 为动态可行与违约量，`progress` 为实际入分的进度项。进度无效时六条均为 0，`advance` 的缺值不作 0 米。`obs/road` 为 C01 原始栅格净距，`box_o/box_r` 为无圆角矩形诊断。`raw`、`halo` 为是否曾触发。`all_risky` 表示六条各自至少命中障碍或道路的 0.5 m 层。
- `diagnostics.csv` 的 `native_collision` 与 `native_offroad` 为使用原生几何的首触 tick。`actors` 是候选相交的原始 ID。`*_vs_*_ticks` 统计 64 点内两判据不同的帧数。候选判据使用固定未来交通，仅用于诊断。实际事件见 events.csv。线代理和原生车道包含判据不得互换。
- `controls.csv` 实际发控对应区间 [t,t+0.1s]。`steer/act` 是 t 发起的命令，在 t+0.1 的控制器行落盘。`steer_state/acceleration` 是该行执行器状态，`next_x/y/z` 是下一次真实 rig。`mpc_vs_sdk_m/rad` 为 64 点最大误差，另有完整 65 点 request 与 MPC 核对。历史 A 无内部 tap，只核对保存的 controller_request 与 SDK。`first_track_xy_m` 为下一实际 rig 在当前局部平面与所发计划第一个未来点的距离。
- `costs.csv` 的 `compose_s` 包括启动、预热、原生评价、视频与容器退出。`launcher_s` 另含准备、审计等启动器内操作。`job_MB` 为落盘时目录内普通文件逻辑字节总和除 10⁶，不含软链接，历史 A 另含已有评价资料。GPU 以 1 秒采样的整卡占用和负载记录。`driver_peak_MiB` 是模型记录的 CUDA 峰值，`runtime_peak_at_decision_MiB` 是决策时 runtime 进程最大 RSS，两者都不代表整个容器组。A 缺少 runtime RSS 记录。
- 耗时分位数只取 N−1 个真实控制区间。`driver` 含 RPC，`model` 是模型段，`query_score` 从快照到完成 S v1，`hook` 含读入、坐标核对和封存至写 JSONL 前，`issue` 从接入点到送控，`solve` 只跨原生求解。`request_to_cmd` 从 driver RPC 开始到 controller RPC 完成。`drive_cycle` 是相邻 driver 请求间隔，包含其间服务开销。各字段有重叠，不相加。`terminal_*` 单列末节点。`over_100ms` 是耗时超出 100 ms 的区间数，10 Hz 为仿真时基。

## 闭环评价

`events.csv` 是全部共同节点和原生 `in_score` 掩码。`motion.csv` 使用原生收缩圆角车框，`raw_edge_m` 沿原生最近路缘选择方法计算，缺少满足高度与范围条件的线时为 NA。前后对象从高度重叠、当前横向中心差不超过 2.5 m 的对象中按纵向符号和净距选取，速度由相邻 0.1 s 车框中心差投到当前自车航向，只用于描述。`contacts.csv` 按相同对象、离散采样连续合并接触，方向改变不中断。`first_fault_us` 表示首次前或侧向标志，不是法律责任认定。

`outcomes.csv` 包含每个会话的原生内部裁窗和完整共同窗。`U_native_full` 仅 A 长日志有值。`native_at_cut` 是本次原生短会话落盘结果。`local_pairs.csv` 每行一对，所有差值为 C−A。`net_along_gt_m` 取末、首车身中心沿完整 GT 线投影的有符号差。`driven_xy_m` 为真 rig 折线长度。`a_rms_mps2` 是执行器纵向加速度的均方根，jerk 和转向速率取相邻完成态差除 0.1 s 再求均方根，不引入预热导数。跟踪 RMSE 是逐区间首点的平面距离均方根。它们是诊断量，不改变 U 或 S。

## 附加审计

`S5_edge.csv` 对 A 与 C 的实际真 rig 逐节点做独立诊断。`native_edge_m` 是原生圆角、缩小车身至原生最近同层路缘的距离。`rect_edge_m` 用实际标定整车长宽、当前三维姿态与 C01 同高度规则，求局部完整矩形至记录线段的最小距离。零表示相接或重叠。两者在外形和路缘选择上均有区别。该表既不改变原生裁决，也不把触线解释为驶出了完整可行驶区。

`risk_by_session.csv` 的每个分母为实际驾驶区间数，不含末节点与预热。grid、buffer、rectangle、native 各看对应判据的 64 帧内是否曾触发障碍或道路。all_six 是原始六条均触发的决策数。avoided 指同一节点原选触发、S 获选未触发。introduced 为反向变化。A 和 shadow 没有执行 S 获选。该表描述固定候选，不能当作闭环事故数。`tests/telemetry.csv` 记录原生性能图告警、独立显存样本数和原生失败会话数。

`camera_check.csv` 逐槽位记录首决策 SDK 使用的相机 ID、曝光时间、帧字节摘要、解码后任一通道改变的像素数和每通道绝对差。每对 22 帧。仅在字节不同时比较解码后的原始 8 位图像，比较不进入选择器。未保存任何回传图像像素。
