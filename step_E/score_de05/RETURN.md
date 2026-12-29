# DE05 · 统一道路缓冲触碰判据

先读 [REPORT.md](REPORT.md)，再查 [场次](tables/sessions.csv)、[同组版本对照](tables/versions.csv)、[同版配对](tables/paired.csv) 和 [S5 时序](figures/S5_all.png)。本批只使用三个开发场景。协议、训练、评分总表及 DE04 档案均保持原样。

## 解压后独立复核

在解压根目录用 Python 3.11+ 和 NumPy 执行下列命令，无需 GPU、容器、模型和仿真。生成环境使用原机 Python 3.12。若有中断场次，附件最后一条命令按 `tests/attachment.log` 中已导出场次加 `--session`。

```bash
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py
python3 -B task/verify_road.py --actual fixed/production.npz --closed .
```

* `verify.py` 检查封条、时钟、输入截止、全部已保存有效道路位置、无效掩码、风险、Q、排序、分支、接纳、终点、65 个 MPC 实收位姿、U 及原始事件。SDK 与 OUT 由冻结 `dynamics.py` 重新评价，搜索方案用归档约束峰值复核 F。每场在原机还从 ASL 与独立规划快照重建并重算，见 `code/host/step_E/online_de03/{validate,recheck,proof}.py`。小包不含全量 ASL、车载相机流、场景或模型，无法独自完成原始传感器重建。
* `task/` 原样附任务书、参考脚本及固定样本。`fixed/production.npz` 与 `task/fixtures/S5_index.csv` 同序，`fixed/winners.csv` 与 `options.csv` 给出改选依据。固定表中 S4/S5 后缀代表 DE04/DE05 两个算法版本。`fixed/DE03/` 保存早期故障与全不可行输入复测，不能把它当作新闭环决策。
* `tests/` 有边界测试、旧新空间分档、C++ 引导风险、固定池和故障复测。`evidence/` 有 CPU/GPU 预检、清单、版本、时钟、封条、实际加载记录、尝试与安全检查。`VERIFICATION.txt` 是打包前的独立核验输出。归档外另存解压复测日志，防止生成自引用摘要。
* `closed_loop/<组>-<场景>/` 中 `trace_index.csv` 按 0 基行号对齐 `traces.npz`。`road` 是原栅格，`box_r` 是同站位完整车身有符号几何净距。`om/rm=0` 分别表示障碍/道路有效。未评分的未知位置查掩码。`command_row` 对应 `schedules.npz` 的 `b`，只用于有调速命令的方案。`proposals.npz` 保留六原候选，`decisions.csv` 用引用行连接父、参考、选项和 OUT，`native.npz` 保留 OUT、请求和 MPC 实收。B/C 的 `plans.csv` 只列选中计划。D/E 另有 `trajectories.npz` 和分阶段 `plans.csv`。`controls.csv` 尾行仅为末诊断。`events.csv` 包含截止时钟内所有原始帧，`in_score` 区分 U 计分段。
* `tables/road_consistency.csv` 的 all 是不重复的存档轨迹行。P 在搜索中重新查询，与其对应的 SDK 是两条独立计算记录。ranked、terminal 和 OUT_subset 是子集。逐场有效帧、轨迹、决策分母分别列出，跨类别相加会重复。`road_actual.csv` 仅是实际驾驶状态。碰撞事件、缓冲侵入和原生越界互不替换。
* `code/bridge/` 是研究代码。`code/active/{D,E}` 是因果与记录未来两种实际容器扩展源码，`code/host` 是实际主机源树，动态库从源码重建。`code/deployed.patch` 对照 DE04 的三棵树，`code/bridge.patch` 给出此次新增源文件与 README 增量。`code/DE04_offline` 仅供主机使用。原始回放需要原机各历史批次与封存的 DE04 部署清单。详见 `code/bridge/step_E/score_de05/README.md`。
