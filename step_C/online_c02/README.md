# C02 · 在线真实未来 BEV

这个目录只接入固定的记录交通和这批开发场景。原生 runtime 仍拥有场景、时钟和车辆状态。Edge 继续生成原序六条候选，S v1 在 runtime 内选出其中一条，原生 MPC 跟踪收到的原始载荷。

- [复现与隔离规则](REPRODUCE.md) 说明离线重算、独立检查以及另起一次开发批次的步骤。
- [原生源码定位和数据流](source_trace.md) 说明每个输入在什么时刻可用。时序、数据来源和发控必须分别通过读回。
- [表格字典](TABLES.md) 定义计数、单位、归因边界与缺失值。

| 入口 | 行为 |
|---|---|
| `clock.py` | 纯整数 A–K 共同时间界限。无第三方依赖，使用者只需共享边界 |
| `source.py`、`world.py` | 绑定同会话非交互交通及生命周期，构造只读世界索引 |
| `navigation.py`、`bridge.py` | 一份道路和环境，六条独立查询，复用 C01 原始栅格和 S v1 |
| `launch.py`、`live.py` | 专用 Compose 项目，原生请求返回后拦截一次，`shadow` 保持原选，`C` 用获选载荷 |
| `check_local.sh`、`history.py`、`knots.py` | 核对历史、独立重建、轨迹采样间隔审计 |
| `batch.py`、`validate.py` | 仅允许列出的六个会话，串行执行，逐场读回 |
| `counterfactual.py` | 进程内两份独立原生控制器，复算首个分歧 |
| `evaluate.py`、`contacts.py`、`geometry.py` | 原生共同窗重评、实际事件与规划诊断 |
| `post.py`、`datasets.py`、`assemble.py` | 生成单场结果与配对表 |
| `verify_return.py` | 在新目录仅用 Python 标准库核验包和核心数值 |

**开关。** 原生 A 使用原入口，不调用本目录的启动器，也不挂任何 C02 代码。旁路仍有额外查询、日志开销与共同截止，不能替代完整 A 会话。实际 C 只改变送给原生坐标变换的轨迹。驱动器内部缓存和 ASL 的 `driver_return` 仍保留 Edge 原选。实际执行查 `controller_request`、控制器 tap 和下一状态。

**限制。** 路面为道路边界线代理。只支持已核实的录制交通、EGO_ONLY、零规划延迟、同向 rig→车身外参、100 ms 时基与 64 帧支持。遇交互交通、未知栅格、异常时序或其他不受支持条件，停止并保留证据。这里没有路径修正、速度优化、补空、时域缩短或 A 回落。
