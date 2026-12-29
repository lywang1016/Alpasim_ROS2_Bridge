# DE04　回传包使用说明

先读 [REPORT.md](REPORT.md) 和 [逐场结果](tables/sessions.csv)。本包只包含开发小批。旧分固定输入、新评分重新搜索和独立原生闭环分开存放。没有更新正式表，未运行正式集。本包中的 S v2 是第一版试验权重。

## 包内复核

在新目录解压。Python 3.12 和 NumPy 即可读回摘要、重算风险及判定，并核对原生参考轨迹。重新执行原生仿真需要外部依赖，见下节。

```bash
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py
python3 -B verify.py --session D-S5
```

校验代码使用逐帧数组独立计算风险、Q、S，按优先级核对选择、条件调用、每个完整评分方案的接纳、最终 OUT 摘要和 MPC 读回。运动学 F 与校准几何的全量再求解依靠本机封存的 ASL、原始输入及主机验收器，见各会话 replay_check.csv、pilot.csv 及 evidence/launch_logs。包内的二次核验使用已导出的 F、轨迹和逐帧查询结果。VERIFICATION.txt 是打包前的数值验证记录。摘要清单在最后写入，不包含自身。

## 如何定位证据

- [fixed](fixed) 中 six.csv 每六行对应 checks.csv 一个节点。traces.npz 中 raw_* 的维度为节点、候选、64 帧，fixed_* 按 pairs.csv 原 P/T 行号。de03_fixed_pairs.csv 固定原先可接纳的 T，不重跑优化。de03_v2.csv 由任务包程序产生，只有四个指定节点另有重搜列。e02_fixed_pairs.csv 独立使用任务包 E02 固定计划，输入在 reference/DE04_Score_v2/fixtures/e02.npz。
- [research](research) 每个节点保存新搜索的逐项结果、失败理由、R2.7 试验、可行性及树中所有完整查询。四个索引只用于历史断言。offline_outputs 保留三次原机回放和一次集成后测试的原始输出。
- [closed_loop](closed_loop) 以组别和场景命名。每场包含门检、日志摘要、原生轨迹、实际 MPC 读回、六选一、搜索分支和未采用方案。native.npz 的第一维是发控步，t、req_t 与 mpc_t 有起点及 64 个未来点。proposals.npz 的第一维包含只诊断的末节点。trajectories.npz 按 step、role 标识 D/E 的 P、OUT。controls.csv 保存控制、物理和下一时刻的交接核对。
- trace_index.csv 的 row 从 0 开始，对应 traces.npz 的第一维。obs、road 是未额外缓冲的栅格净距，box_o、box_r 是同源的完整车身有符号净距，单位 m。障碍和路缘净距分别在 10 m 与 2 m 饱和。hit_c、hit_r 为单次 0.5 m 阈值命中。om、rm 非零的格点未知，不作无风险处理。第二维是从 +0.1 s 到 +6.4 s 的 64 个时刻。首触 tick 为 1 到 64，0 表示无触碰。ticks 为帧数，乘 0.1 得秒数。peak 和 integral 的单位是 m 和 m·s。
- SDK 行含全六条。P 是同一父轨迹经 C++ 复查所得记录。G/Z0 为参照，T/ZT 的 base/strong 后缀为进入完整查询的速度方案。ranked 表示实际完成评分。selected 对 SDK 表示父轨迹，对优化方案表示分支胜出。P 保留时 SDK 和 P 两个角色可共同指向实际下发，发控只计 pilot.csv 中的 issued，不累加 trace_index 的 delivered。decisions.csv 的 *_row 可直接回查。未达到 64 帧的搜索内部状态与稠密道路数据保存在原始 tree 文件。
- [tables](tables) 汇总完整场景、配对、首触、F 分布、恢复、分阶段结果、接纳和拒绝原因以及舒适代价。事件和优化记录的统计单位不同。进度无有效参考时沿用冻结逻辑并单列缺失次数。全不可行修复率分母为实际触发的修复数，无分母时为 NA。
- 独立后验评测见各场 outcome.csv、events.csv、motion.csv、episodes.json、segments.json 与 plan_risk.csv。后者的记录未来风险是封存后的反事实诊断。它不作为 B/D 侧的输入，不能等同于闭环碰撞事件。

## 源码和复现

[code/bridge](code/bridge) 保存涉及的五组研究树，包含原有未提交代码。bridge.patch 只列本次新增目录和四个 README 的增量。code/active 保存两种容器内实际加载的代码树，二进制按清单重新编译。runtime.patch 与 DE03 存档扩展比较。code/host 是独立主机验证树，覆盖部署所需模块时保持 v1 原文件不动。原始参考包在 reference/DE04_Score_v2，测试、构建、硬件、时钟、原始文件摘要和尝试记录在 evidence。

宿主机按 [版本入口](code/bridge/step_E/score_de04/README.md) 运行。不要用包内源码覆盖有改动的现有工程。命令与已使用的本机路径见 [复现记录](RUN.md)。实际 GPU 运行需要当前原生 checkout、缓存资产、容器、历史原始会话与配置，压缩包不复制模型、USDZ、相机日志或整份 ASL。原始数据及首次尝试原位保留，跨机应重新映射根目录。
