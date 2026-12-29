# C02 源码与证据索引

行号对应原生 `0fceec9ebc917a7f910811b677739ddebbabba51`、Bridge `6220d802902bef2937bbeabe231c38a0bcde2b9e` 的实际工作树。原生路径从独立官方工程开始。缩写 RT、EV、CTRL 分别指 `src/runtime/alpasim_runtime`、`src/eval/src/eval` 和 `src/controller/alpasim_controller`。C01、C02 指 Bridge 的 `step_C/offline_c01`、`step_C/online_c02`。文件级 SHA、运行命令及输出位置见 provenance.json。以下区分源码语义、现场核验与尚未验证的外推。

## 时钟在驾驶前固定

| 位置 | 可验证事实 |
|---|---|
| `RT/unbound_rollout.py:108–183` | rig 的 `time_range_us.stop−1` 是文件内最后时刻，渲染从首个完整相机帧起步。本配置首策略与渲染对齐，接管为 render 加 2,200,000 µs。原计划步数取请求 199 与剩余整步数的较小值 |
| `RT/unbound_rollout.py:507–516,589–638` | 交通裁到原 `end_timestamp_us+1` 的半开窗口，去空、过滤短轨迹。即使 USDZ 更长也只使用这次原生会话授权的录制范围。三秒最短生命周期来自生效配置 |
| `C02/local.py:get_source`、`source.py:clock_for`、`clock.py:28–80` | 离线从资产和原生配置预先算出整数界限，在线再次用 unbound 原生时钟核对。t₀ 是首个 Edge 决策。令 R 为原生未缩窗的最后可达交通时间，原计划末决策 D 为 R 减一个控制步。t* = t₀ + 100000 × floor((min(D, R−6400000)−t₀)/100000)。所有端点含该点。尾部个数从 D 和 t* 计算 |
| `RT/event_loop.py:442–543,555–556,681–692`、`RT/events/base.py:40–53`、`C02/launch.py:overlay` | 预先建立完整交通索引并追加 t* 的终止事件。到达 t* 的状态由上一控制区间提交，策略优先级 20 先完成诊断，结束 30 阻止控制器 40。没有删除后 64 帧交通。原生会话元数据和部分原生日志的计划步数仍是长计划，不能据此算实际存活时间 |
| `clocks.csv`、`coverage.csv`、`controls.csv` | 逐会话比对原始请求、实际最后状态、末次控制、ASL 事件和下一状态。长期 A 的 t* 决策后仍有控制，仅共同窗记账到 t*。新会话 t* 没有控制器请求。其他组复用 first/planned_last/source_last 三个时间即可 |

## 从 USDZ 到一次在线选择

1. `src/utils/alpasim_utils/artifact.py:66–84,179–188,199–270` 读取 USDZ 的固定地图和 `traffic_objects`。`src/utils/alpasim_utils/scenario.py:318–383,386–420` 进行记录轨迹平滑、裁剪、生命周期过滤。本轮启用原生平滑。C02 在线只接收已处理结果，独立复核重新打开同一 USDZ 由原生处理一次。静态标签不使对象永久存在。
2. `RT/event_loop.py:624–661` 的会话绑定和 `RT/services/traffic_service.py:44–120,139–169` 的 skip 分支使用同一录制交通。`traffic_session_request.logged_object_trajectories` 在初始化可见。实际 tick 只遍历生命期支持的非 EGO 轨迹并 `interpolate`，先按时间采样再做线协议转换。`RT/events/physics.py:94–173` 和 `RT/events/step.py:41–86,121–179` 提交采样姿态并写 `actor_poses`。EGO 的记录是车身框中心。ASL 用于事后复核。
3. `C02/source.py:33–85` 在原生 traffic_objs 上复刻同一时间采样和姿态序列化，使用原 ID、类别、实测尺寸及闭合的对象支持区间。`world.py:126–165` 按会话、资产版本和整型时间建只读索引。每帧核对有效 ID 集，合法空场与未知帧分开。当前结构每个原生 ID 是一条受支持的连续轨迹。原生若改为同一 ID 多段且含显式缺口，需要重新适配，当前拒绝冲突和缺帧。`tracks.csv`、`wide_spacings.csv` 另查原始节点稀疏性，连续插值不等价于每 100 ms 都有原始观测。
4. `RT/events/policy.py:87–127,144–161,188–225,249–267` 的观测屏障后才进行当前决策，真实 `ego_trajectory.last_pose` 是后轴 rig，估计姿态用于还原 Edge 局部计划。`RT/services/driver_service.py:166–218,286–344` 异步提交状态与路线并取得六条轨迹和原选。原生 A 采集点 `step_A/a_pilot/capture.py:92–123` 先保存 SDK 数组，运行时在 `drive` 返回后、估计系转真值系之前调用 `C02/live.py:40–105`。只读已完成的当前 SDK xyz、rot 与当前索引，核对 65 点载荷的 t₀ 和后 64 个时间。无未来自车输入、历史 A 结果或未来图像。
5. 初速为最新上报给 driver 的有符号 `linear_velocity.x`，前轮角和执行器加速度来自已完成的上一步 `CTRL/system.py:368–401` 在时间 t 的状态行，挂载版在记录后 flush。没有用本次控制求解产生的输出。首个真实控制 `coerce_dynamic_state` 复位来自原生 GT 交接，参见 `RT/events/controller.py:96–132`、`CTRL/system.py:156–174`。ASL 后验核对路线、当前自车估计、已完成控制状态的顺序。路线尾部 NaN 只允许连续无效后缀，投影不足或有缺口按原版冻结所有候选的进度贡献，选轨仍使用其他项。
6. `C02/bridge.py:10–16,29–93` 传世界系非自车轨迹和唯一真实 rig。`C01/grid.py:72–162,163–276` 先以完整姿态做三维变换，再投影到 x 前、y 左的平面。行向量 (pW−oW) @ RWB，姿态 RWBᵀ @ RWi。地图每步对齐一次。SDK 后轴局部点加一次旋转后的车身标定偏移。本批旋转外参为单位，非单位输入明确拒绝。`world.Snapshot.projected_boxes` 只供诊断。
7. 一次 `grid.environment` 供六条共同查询。0.25 m，x∈[−80,240)、y∈[−80,80)，1280×640，稀疏足迹和路缘查询。保留语义、世界 z、垂向相交、路缘三米同层、覆盖及端点歧义掩码。无完整路面，线代理无法证明拓扑可行驶性。`C01/span.cpp`、`Trajectory_Score_v1/scoring.py:10–97` 以 10/2 m 封顶，0.5 m 只施加一次，原权重 6/7/4。先 S，再 Q，再原选，再较小 SDK 编号。六条全有风险也选最高分。`progress_score.py:38–60` 区分没有参考与真实零进度。
8. `C02/launch.py:34–106` 只在运行目录生成差异副本和只读挂载。原始 `driver_return` 不变，C 仅替换进入原生坐标变换的轨迹，旁路不替换。`RT/events/controller.py:61–150`、`RT/services/controller_service.py:54–98,251–305` 形成当前 rig 参考。`CTRL/system.py:106–178,290–366` 的原始求解与传播保持不变。围绕 `compute_control` 只加观测记录。实际参考、请求、求解时段、命令、下一真实 rig 分开核对。`counterfactual.py:run` 在会话结束后用两个新 System 重放同一前缀，只替换首个分歧处的一份原始参考。
9. `RT/daemon/engine.py:231–238`、`RT/event_loop.py:634,654`、`RT/services/driver_service.py:110–114` 说明种子零会重新抽取。`step_A/native-hooks.patch:168–175` 是既有注入位置。A 原生 launch 保持不动。新 C 对齐 A01R 实现值，同时核查 SDK、镜像、传感器、配置和资产。`matching.csv` 是同输入与随机状态对照。

## 原生共同窗重算与独立检查

- `EV/runtime_evaluator.py:35–54,140–162,201–219`、`EV/accumulator.py:123–187,270–350`、`EV/scenario_evaluator.py:85–172`。沿原生顺序喂入 ASL 到 t* 的 driver_return，保留预热、原 rollout_metadata、完整 GT 和全部已到达事件。最后一个状态时间必须正好为 t*。用相同 eval 配置、向量地图、ScenarioEvaluator 和原生聚合。离线读回不再次渲染视频。
- `EV/scorers/ground_truth.py:78–181` 保留 GT 全线 G 和原有预热。以末时刻的 GT 插值点投影求可达长 d。进度为全线归一化投影乘 G/d，d 非正时按原生退回倍数 1。`evaluate.py` 在逐帧核对进度时显式检查该分母。保留 A 原长窗 U 和长窗同刻旧比值。所有新短窗均对照实际原生短窗输出。
- `EV/aggregation/processing.py:47–103,711–809,906–930`、`EV/aggregation/main.py:154–167`、`EV/aggregation/scene_score.py:score_rollout`。去预热，保留到首次任意碰撞、越界或距 GT 至少 4 m 的当帧。最先事件后，分母仍取 t*。进度在 0.8 饱和，GT 全长小于 5 m 时按原生赋满进度。内部有责、越界或横向离廊清零。`step_A/a_pilot/score.py:36–104` 与独立 `verify_return.py` 各自检查。
- `EV/data.py:37–94,322–333,1083–1093,2108–2134`、`EV/scorers/collision.py:20–58`、`offroad.py:89–128,197–226` 处理车框缩小、圆角、垂向交叠、前后碰撞与车道包含。原生车辆参数从各场 eval-config 读取。`geometry.py` 事后用 `EV/scorers/candidate_trajectory.py:222–276` 的无额外 cushion 判定完整 64 帧候选。`contacts.py` 按连续接触同一 ID 记录，接触方向变化不自动另算一次事故。

本机证明范围限表中会话、源码版本与固定非交互交通。逐帧一致可证明该原生回放可复现，不能证明插值对应现实传感器每帧真值、交通会响应自车，或模型跨会话逐位确定。
