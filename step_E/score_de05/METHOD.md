## 判据从输入到验收

下表以包内 `code/active/D`、`code/active/E` 相对路径为准。共同模块在两树内容相同。主机文件另标 `host` 或 `score_de05`。`code/deployed.patch` 含部署前后逐行差异，`evidence/DE04` 和 `evidence/container_*.json` 保留两版摘要。

| 环节 | DE04 与 DE05 的对应关系 | 实际位置与证据 |
|---|---|---|
| 几何与有效性 | 两版均按标定平移、旋转完整车身。车长约 4.688 m、宽约 1.999 m，中心在后轴前约 1.312 m。栅格步长 0.25 m。原网格的 `box_r` 是未签名量，六选一必须用 `signed_r`。规划器 World 的 `box_r` 已带符号。| `grid.py:203–261 evaluate_grid`、`footprint_depth.py signed_min`，`step_E/st_e02/geometry.py:157–199,218–231 World`，`step_E/stomp_e01/geometry.cpp:49,86–101 gap/spatial_layers`。相同站位另算栅格与几何，保留高度差、路缘端点、越出支持及侧别警告。每场 `evidence/live/start.json`、`pilot.csv` 中 cpp_signed_r 与 cpp_road。|
| 六选一及父计划 | 原来道路事件取 road，现取 signed_r，传入掩码必须匹配。障碍验证、Q 的两路栅格净距、Progress、Comfort 和 F 优先不变。| `scoring.py:31–40,51–98,112–150`，`step_C/online_c02/bridge.py:59–94`，`step_B/cv_b01/planner.py:35–51`，`step_{D,E}/online_de03/entry.py select_d/select_e`。优化前 `live_input.py:67–75` 同查 P 的 F/S/Q 和首触。`tests/six.csv` 验证。|
| 纯选与触发 | B/C 原样下发得分胜者，包括六条均不可行的显式标记。D/E 的 future_road 只通过 first_r 变化。当前 0 < d ≤ 0.5 不强制改形。当前接触 d ≤ 0、密集硬越界与全不可行仍独立触发。| `step_B/online_de04/pure.py:7–18`，`step_E/online_de03/live.py:347–375` 和 `conditional.py:15–21,39–95`。`tables/branches.csv`、`path_stages.csv`、`all_infeasible.csv`。|
| R2.7 | 原道路档读 grid_m，现读同站位 gap_m。只看正站位，固定起点剔除。静态档仍读 grid_m，连续严重度、硬接触与恢复不改。| `step_E/path_cost/spatial.py:132–179 _layer/path_cost`、`step_E/stomp_e01/layers.py:103–135`、`step_E/stomp_r2/solve.py:112–148,228–256`。旧新同输入的 A、分档和 J 见 `tests/internal.csv`。|
| S–T 引导 | 离散查表位置仍用原 lut。rm 无效令道路查表为 NaN 并走未知分支。原来以 road[si] 判断，现在以 signed_r[si] 同时判断触碰与更新侵入。连续软项仍取栅格。| `step_E/st_e02/geometry.py:304–332 space_time` 的 body，`search.py:76–106 beam`，`kernel.cpp:38–66,126–131,151–156`。`tests/internal.csv` 中固定零速、站位 0、已知 5 帧障碍，扣回原跟踪项后由联合风险反解 C++ 道路风险。|
| 精确终选 | P、G/Z0、所有完整调速方案和 OUT 在自身真实站位重新查询。道路事件同源。仍允许等待、重启及部分走完路径。无缓冲末点须为正，legal_prefix、运动学和禁止引入新原始碰撞的条件保留。参考原时序失去 F 不单独封锁调速。| `step_E/st_e02/planner.py:86–227,251–326`、`geometry.py:295–301`，`step_E/online_de03/conditional.py refine`。各场 `plans.csv`、`trace_index.csv`、`schedules.npz`、`decisions.csv`。|
| 写盘与复核 | 原 hit_r 取栅格，现取有效几何触碰，另存 hit_r_grid、hit_r_geom。原生服务结束、封条验证后才做后验计算。| `step_E/online_de03/live.py:415–436`、`step_E/st_e02/planner.py:112–121`，`host/step_E/online_de03/proof.py:28–68`、`validate.py:86–110,378,522–530,634–700`、`recheck.py recompute`、`diagnostics.py:115–133,290–299`。`score_de05/independent.py metrics/compare6/plans` 从几何重算，`verify.py verify_session` 再验导出。|
| 隔离与版本 | B/D 仅接收已提交到 t0 的当前和历史数据，C/E 读取非自车的记录未来。DE04 的脚本和库保留原解释。| `tables/providers.csv`、`initial_comparison.csv`、`clocks.csv`，`evidence/host_sources.json` 与各场 `evidence/setup/verified.json`。内核导出 solve_de05，主机与两个容器扩展从源重编。`layers.so` 每进程从 geometry.cpp 临时编译。|

### 统计约定与局限

* 有效未来为 +0.1 到 +6.4 s，不包含当前。d ≤ 0.5 m 计触碰，p = max(0, 0.5−d)，z = p/(p+0.5)。首触 k 从 1 起，未触记 0。风险为首触项（有触碰时 (65−k)/64）、帧数/64、最大 z、平均 z 四项均值。峰值取最大 p，累计侵入用 0.1 sum(p)，时长用 0.1 乘帧数。对无效帧查看 rm/om，不用填充值评分。实际驾驶状态另取每个 10 Hz 节点，含末节点，按 DE04 同口径统计累计侵入。首次脱离是第一次触碰段结束到首个清空样本的时长。从未进入或截至终点仍未脱离时为 NA。
* 实驶距离由相邻 rig 的 XY 位移累加。速度初值取 v0，之后取 controls 的 next_vx。加速度使用 actuator acceleration，按区间右端标时。jerk 用相邻加速度差乘 10。前 2 s 有 20 个加速度和 19 个 jerk，不补首值。末 5.2 s 为末 52 个区间。低速附列小于 0.5、1 和 2 m/s 的时长，持续段以小于 1 m/s 描述。速度恢复附列谷值到末速的变化以及谷值后首次达到初速 80% 的时刻，均只作描述。
* 每节点的 s64 指各自未来 6.4 s 的计划末站距。`S5_series.csv` 的 speed 是可接纳的最佳调速项，option 是含 G/Z0 的同路径选项，OUT 再与 P 比较。缺失字段为 NA。`same_pool_DE05.csv` 只重评新会话已有的候选和接纳状态。如果旧掩码遗漏物理接触，该比较留空。它不重建旧触发和旧搜索树。真实闭环各自独立运行，随机流、采样与车辆状态均可能分叉。
* U 保持原生规则和共同截止，原始事件按整个评价窗统计。触发提前截断的首帧仍在计分范围。后续有责或方向变化不回写 U。目标 11 的距离由同层多边形直接量测，接触时为 0，方向取该段首次接触，连续帧只算一个事件。几何路缘代理不能完整表示拓扑内外，2 m 以上净距按原支持上限记录。只据三个开发场景描述现象，不推断正式测试集表现。
