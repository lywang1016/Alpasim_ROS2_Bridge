# B02 在线数据路径与核对方法

以下官方文件相对原生仓库 `0fceec9ebc917a7f910811b677739ddebbabba51`。行号按原始文件，运行插入位置以 `code/native_overlay.patch` 和各场 `tests/<label>/runtime.json` 中的双 SHA256 为准。Bridge 的行号按回传源码。官方工作树只读。

## 一个决策点如何形成

1. `src/runtime/alpasim_runtime/events/base.py:22–52,97–116,157–185` 定义时间、优先级和终止。`event_loop.py:442–539,680–694` 生成并逐次处理事件。`events/physics.py:94–173` 的交通处理与 `events/step.py:41–86` 先完成仿真步，`log_actor_poses:121–180` 广播所提交时刻的在场框。前一步的 StepEvent 发布下一时刻 t 的状态，同一时间戳事件按优先级排序。B 在 await 广播完成后同步接收这一条消息。`observations.csv` 还给出 ASL actor 与司机请求在日志中的独立序号、观测写入前后以及选轨开始前的时间余量。仿真微秒与主机单调纳秒各自比较。
2. `step_B/online_b02/launch.py::overlay` 插入事件钩子，只对已发布的非 EGO ID 查当帧类别、尺寸。`binding.py::box` 是供运行副本调用的导出，`live.py:143–168` 只提交完整 Frame。已知空帧可提交，丢帧、重复、错会话均报错。20 个预热时刻为 t₀−2.0 s 至 t₀−0.1 s。从首决策起窗口含当前帧，一直有 21 个时间点。单目标实际历史可短于 21。
3. `live.py:36–85,96–140` 与 `binding.py::new_session` 核对原生模式、时钟、资产、类身份和导入路径。规划器只取得 Scope、Clock、静态道路折线和车身标定。运行树 `code/runtime_only` 从 B01、C02 接口、C01 网格和 S v1 抽取。`bundle.py::build` 从 world.py 切除 Actor 和 RecordedWorld，不复制 source.py、任何审查表、历史索引或重排程序。运行时编译的 span.so 只保留摘要和源码。`readback.py::seal` 检查镜像容器的实际只读挂载、文件摘要和启动及结束时的模块来源。原生仿真器本身持续持有回放资产。这个隔离针对 B 的输入和代码路径，未对仿真器作安全沙箱证明。
4. `events/policy.py:67–80,197–224` 先等 Edge 返回。`live.py:169–306` 仅读取刚完成的 SDK 原序六选和当前时间的执行器日志，校验时间，核对原选原生载荷与全部候选的坐标、姿态。使用真实后轴位姿、当步路线、带符号速度和上一个已完成的转角、加速度。EGO 框中心用于复核外参。`Session.observe/choose` 每步各一次。`step_B/cv_b01/cv.py::History.forecast` 用相同 ID、类别的当前连续段在世界 XY 平面作首尾差分，单帧保持位置，固定朝向、高度和尺寸，保留图外框。`planner.py:27–55` 只做一份 64 帧预测，调用 `step_C/online_c02/bridge.py::C01Adapter.query`。当前后轴固定系 +X 前、+Y 左，前 240、后 80、左右各 80 m，0.25 m 网格。环境中没有未来自车。未知掩码触发技术错误。
5. `step_C/offline_c01/grid.py:87–162,202–279` 计算净距和掩码。`Trajectory_Score_v1/scoring.py:54–末尾` 统一判定一次 0.5 m，按 S、Q、原选优先和较小下标选择。六条均有风险仍取最高。`step_C/online_c02/navigation.py::route_progress` 与 `progress_score.py:18–62` 沿用不可用时六条路线进度项统一取零的规则，`choices.issues` 给原因。这里的路线投影缺失与官方沿 GT 的闭环进度分开。

## Edge 与 MPC

`src/driver/src/alpasim_driver/main.py:197,729–756` 逐会话缓存原始 selected_plan。`models/alpamayo2_edge_model.py:138–152,190–256` 先从相机、历史自车、导航等生成六条，再把 previous_plan 传给 select_trajectory。`models/trajectory_selection.py:70–126` 首步取 0，以后在共同时间点比较当前位置系的平均横向差。实际策略为 CLOSEST_LATERAL，未向模型回写 B 的选择。车辆改变会影响下一次观测。`cache_check.py::check` 按 ASL 感知位姿与 SDK 原始数组重放原生选轨函数，直接核对下一步保存的 previous_t、previous_xyz、previous_q。额外计算仅把上一缓存替换成实际下发的计划会如何改变当步原选，不回写驾驶。

`services/driver_service.py` 保留本步原始返回，原有 driver_return 不改。B 在 `events/policy.py` 估计到真值变换前取相应候选的原消息。旁路仍用原选。`services/controller_service.py` 记请求和返回，`src/controller/alpasim_controller/system.py:306–320` 在 compute_control 前后记录原生参考、求解状态与时间。`validate.py::check` 用请求与参考的 t 加 64 点，以及原始 SDK 六条各自 64 点核对位置和旋转，位置误差为三维欧氏范数，角误差为相对旋转角。两者都须严格低于 0.001 m 或 rad 对应阈值。同步比对下一个真实 rig、执行器与观测。第一点跟踪差是车辆响应，不是参考误差。

`step_C/online_c02/clock.py:49–83` 预先按录制支持计算 t*，在该时刻 Policy 优先级 20 完成诊断，再由 SimulationEndEvent 优先级 30 截止，Controller 优先级 40 无机会发控。末节点没有请求可反推后轴，采用当时冻结的真实 rig 并以 ASL EGO 中心及外参交叉核对。`launch.py::run` 在容器退出后写 sealed.json 与 finished.json。`batch.py` 为读回另启进程，技术验收通过才启动下场。

## 封存后的证据

- `readback.py` 从 ASL 重建含预热的观测序列并逐数组核对。`validate.py` 重放每次选择，首、中、末再从空会话按截断前缀重算。post 阶段不进入原生容器。
- `step_C/online_c02/local.py::get_source,meta_for` 与 `source.py` 仅在离线重建同场记录未来时使用。重建与实际 ASL 重合部分、A01R 全长固定交通和 t* 后 64 个时间点分别比较。`recorded.csv` 使用本次会话当前后轴、候选和状态。原生无缓冲计划几何由 `geometry.py:52–145` 另算。`post.py::pair_hits` 逐目标重新核对所有邻近栅格对，防止最近 ID 遇并列时漏归因。
- `step_C/online_c02/evaluate.py:32–168` 用安装的原生评价器、聚合规则与共同窗重算 U。`contacts.py:25–128` 从实际车身碰撞多边形按 ID 合并连续接触，与官方逐帧方向一致。合并不跨断帧。`road_detail.py` 再用 S5 实际后轴、完整矩形和同高度路缘独立计算间距。`verify_return.py` 能用包内 CSV 重算分数、择优、计分截止、U、控制关系与连续事件，原始日志和几何数组复核须使用本机数据目录。

