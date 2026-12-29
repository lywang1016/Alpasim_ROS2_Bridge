# AE01.1 运行与复核 · B–E 进度 DE07 与 D/E 终选 DE06

[学校初始化、五条独立命令与取包](../README.md)。所有命令从仓库根目录执行。只在学校授权启动正式实验时使用无选项的组命令。

## 入口和来源

两个 shell 入口统一使用 UTC。Wizard 记录的无时区 run_time 和容器 Prometheus 查询起点必须用同一时区。仿真时钟仍来自原始记录，性能计时仍用单调时钟。

官方无界面绘图器只展开运行名、UUID 和时间窗口。部署时在独立仪表板副本的汇总查询中将 worker_id、method 展开为官方 All 默认值，作为只读显示资源挂入 runtime。逐场 telemetry_plot 保留来源和实际 PNG 或错误文件状态。原生控制、采集、评价和驾驶统计均独立于该图。

- `run_full.sh` → `dispatch.py` → `release.plan`。`--dry-run` 只向标准输出写计划，执行路径使用相同的行对象。`release.lock.json` 和 `contract/freeze.json` 固定公共协议、开发及正式清单、SDK、原生 SHA、部署清单和字段。旧 P1、875 和 DE05 的 12 场顺序不会提供正式键。GL 为协议指纹，GM 根据每组实际资产、重复号、渲染起点、首决策及共同终点计算，原 CSV 字节哈希另列。配置与每组方法指纹分别记录。
- `setup_school.sh` → `school.py`。`--check` 只验证已有资源，仍写短暂探针和预检证据。`--smoke` 完成初始化后跑两版开发集的五组。主机使用锁定官方环境，容器从镜像和只读目录启动，编译 span、E02 和 layers，验证动态加载、图像纹理、导航、GPU BF16、注意力和单卡对应关系。需要实际小样确认渲染、原生 MPC 和模型推理。
- `sources.json` 将历史运行布局映射到本仓库。`deploy.py` 按清单逐字节校验。有名称相同而内容不同的 world。B/D 用 D 树，无记录未来 source，来自已提交步的当前观测，先积累历史，`step_C/score_de05/causal/world.py` 只在部署时映射到对应名。C/E 用 E 树的记录查询，只读允许的记录交通。A 不挂研究规划包。B–E 运行补丁由官方文件、原始 A 采集补丁和有限替换生成，所有覆盖文件必须和 `contract/overlays.json` 一致。控制器在调用点前后观测，不替换求解器。
- `capture.py` → `step_A/native_run.py`。每场先获取资产和原始时钟，以原生 UnboundRollout 的有效记录边界为 T_src，再按时钟计算截止。检查 rig 单调性和采样间隔（允许原始微秒抖动），记录各交通对象生命期并验证生命期内原生连续轨迹查询。保留强制段、t* 事件与末次纯诊断，不从失败时刻回推窗口。`ledger.py` 封存所有文件摘要。原始日志、随机状态、22 张输入的来源与摘要、候选、参考和实控都留在 NAS。
- `readback.py` 验证实际镜像、挂载、配置、模块、输入时间与权限、六条顺序、F/S/Q 及终选、优化复评、MPC 接收和求解。`assessment.py` 核验原生时限与完整驾驶窗、投影进度分母、原生分数复算、责任、道路、TTC、PET、参考误差与控制。`deliver.py` 在封存后调用，按尝试索引估计覆盖和耗时。FZ 从资产就绪的 prepare 起至 execute 返回。早期 SMOKE 另标文件落盘至返回的估计。GA 含场间等待、重试和实际下载，排除事后重评与打包。GB 使用 Compose 分配区间。FF 是单模型进程 CUDA 分配峰值，FG 是包括渲染的整卡采样峰值，外部占用不清则进入待复核。时延样本逐步保留，合并再按线性分位数计算。末诊断没有控制耗时。
- `exporter.py` 只导出必要明细与索引。同卷创建、验证、原子公布，拒绝覆盖内容不同的已有包。`check_package.py` 重算 183 列并检查逐步证据，正式 COMPLETE 包再过随契约的 `verify_release.py`。归档中的 `checks.json`、包外 `analysis/<SHA>/evaluation-*/validation.json` 和同级 ZIP 校验值用于定位。人工审核 V、EY 不自动填写。规则机会不足时查 `coverage`、`missing` 和字段分母。当前未接入可靠路权/放行和任务终点成功定义。额外编码或独立 BEV 解码未启用。分段耗时不要相加。
- `FORMAL` 只从当前签收目录进入，`SMOKE` 和 `SYNTHETIC` 不共享正式输出或选择器入口。全场驾驶失败照常计权。存在不完整证据时保留失败索引和 PARTIAL，不能按驾驶成绩补跑。恢复前确认历史容器都已退出且 NAS 未掉挂。终端状态非零时先读具体故障，不删除既有命令与封存。

## DE07 规划进度

部署器先核对 `sources.json`，仅对 D/E 应用 [DE06 绑定补丁](../step_E/online_de06/bind.patch)，再对 B–E 的临时运行目录应用 [DE07 进度补丁](../step_C/online_c02/progress_runtime.patch)。每一步都核验完整文件清单及摘要。见 [DE06 锁](contract/de06.json) 和 [DE07 锁](contract/de07.json)。A 保持原生选择和原方法指纹。

每个决策先按 SDK 原顺序取六条原始候选。当前车身中心为 `off`，未来中心为 `xyz + rot @ off`。取 XY，计入当前点到首个未来点，共 64 段。以米为单位，在任何筛选前冻结一次基准。

```text
L_i   = sum(norm(c_i[k] - c_i[k-1]) for k in 1..64)
L_ref = median(L_1, ..., L_6)
score = clip(1 - max(0, L_ref - L) / max(L_ref, 1.0), 0, 1)
```

当基准为零时所有候选得 1。D/E 在同一基准下按 6.4 秒内的时序位姿复评，包括部分行驶、停车和制动。导航仍供 Edge 使用。S v2 其余项、0.5 m 缓冲、搜索参数、官方 U 和沿路线净进度评价不变。

`run.json`、启动记录及逐步选择记录使用 `progress_version=xy_length_median_v1`。读回核对真实部署摘要、六条原始弧长及得分，包括终点诊断。D/E 另外核对完整终选池。旧包按其原始部署和投影规则解读，禁止混用版本或续跑不同版本的场次键。

最小 CPU 检查需要 Python 3.11+、NumPy、SciPy、PyYAML 和 GNU patch。它在临时目录验证四组运行源码，检查原始六选一、优化复评和独立读回，无需 GPU、容器、历史实验、下载任务包或机器配置。

```bash
PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" python3 -B experiments/tests/test_de07.py -v
```

## DE06 的两次选择

D/E 在 `run.json` 中另记 `final_version=DE06`。实时入口把首轮进度对象交给[统一终选](../step_E/online_de06/selection.py)。B/C 在六选一后直接交付，不进入优化池。以实际只读挂载、导入来源和文件摘要为准。

1. 首轮六选一按 F、S₂、Q、原选优先和索引破平。Q 使用 DE07 规划进度。P 保存原始位姿、索引、时钟和哈希。其余五条不进入终选。道路条件或六条全不可行时仍按原有条件调用 STOMP R2.7，S–T E02.2 生成完整速度时序。
2. 在旧分支缩减前保留所有有完整时序且可评分的 G/Z0、S–T 方案。P 和这些方案使用同一初态、同一组 BEV、导航和进度基准。按 [全精度顺序](../step_E/online_de06/order.py) 比较 F、S₂、Q，同分保 P，余者按生成顺序。重复哈希保留来源。0.5 m 缓冲触碰与原始接触分列，稠密道路前缀记录起点、恢复和复触。已知道路和障碍风险进入冻结评分。旧 `eligible`、`road_ok`、`introduced_raw` 只用于追溯。无解时仍可选 P。缺图、时钟错位、损坏和软件故障不得作为正常无解。
3. 普通候选含 P 全 F=0 时，才用实测速度、加速度和转角尝试受约束减速。完整制动方案同池评分，无法形成时记录 `brake_error`。若最终仍全 F=0，保留 `all_F0` 并发出全池最高分参考。此策略仅用于仿真。完整可信 P、输入和运行链路正常的非终端决策只发一条，终点不发。实际 MPC 收到、失败、沿用分别核验。

原始目录 `live/choice_*.npz` 保存六条及 P、OUT，`tree_*.npz` 保存各阶段轨迹、接触层和终选池位姿，`search_*.json` 的 `metrics.DE06` 保存池顺序、得分、旧判定和制动记录。末诊断无搜索树。原生包 `scenes.jsonl` 中 `steps.winner` 为 P 的零基索引，`chosen_id` 为终选项。局部 `out_local_hash` 和线上 `reference_hash` 使用不同编码。[独立核验](../step_E/online_de06/review.py) 重新计算完整候选的 F、S₂、Q 和顺序，`readback.py` 再比对带当前点的 65 个时刻和位姿。实际事件与预测风险分列。DC–DF 已退出报告，仅保留 null 兼容位。HB 和 HC 不输出。

## 不启动正式实验的检查

### 历史无有效输出记录

学校联合自检遇到单组的 PARTIAL 退出码 2 仍检查下一组，汇总后以 2 退出。启动器故障则中止，避免在异常的环境中继续启动。

旧 D/E 的 `NO_VALID_OUTPUT` 属于驾驶结果。使用 `check_package.py` 可直接读旧包。按当时逻辑重建旧 SMOKE 分析时，在独立工作树检出 `986fab927980edfb267a61b0a13a5d7a3616d5d3`，传入各自的原采集 SHA。不要用 DE06 场次键续跑旧档案。封存后按实际 ASL、原生回执、SDK、控制器账本和搜索树核对输入、首个未发控节点及最近一次成功发控。有效前缀保留在 scenes.jsonl，valid 只表示记录可审计。最后未发控节点仍记录 RPC、选轨与优化开销。没有共同终点时 U 和整组 X 留空。N/O 计入已取证驾驶，P 排除缺安全标志的场次，R 计一次，Q 不将其归为技术失败。分母见 field_audit.json，PARTIAL 不得录入正式成绩。已有驾驶失败不会被重试。

### 离线命令

`N` 指向已经锁定的独立原生仓。验证脚本只读仓库、写临时目录。最后一行对生成出的合成包运行独立检查。原始 ASL 级别的回读由运行入口自动完成。两个独立检查器都不能代替原始读回。

```bash
python3 -B experiments/test_contract.py
python3 -B experiments/verify_release.py
AE01_NATIVE="$N" PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" "$N/.venv/bin/python" -B -m unittest discover -s experiments/tests -v
plans=$(mktemp -d)
for group in A B C D E; do bash experiments/run_full.sh "$group" --dry-run > "$plans/$group.csv"; done
python3 -B experiments/verify_release.py --plans "$plans"
sample=$(python3 -B experiments/synthetic.py | tail -1)
python3 -B experiments/check_package.py "$sample"
python3 -B experiments/verify_release.py --synthetic "$sample"
```

## 开发记录的独立复核

单独复验 D/E 时先执行 `bash experiments/setup_school.sh --check`，然后按需选择 `bash experiments/run_full.sh D --smoke` 或 `bash experiments/run_full.sh E --smoke`。两版开发场景使用真实运行入口。相同种子不保证原生自然采样的候选逐字节相同。开发包与校验值在 `<archive>/SMOKE/<采集SHA>/<组>/analysis/<分析SHA>/<组>_SMOKE.zip` 及相邻 .sha256。正式命令、断点恢复和每组一个正式包的规则见[根目录](../README.md)。

正常使用 `--smoke` 即可。发布验收调试时可用 `--collect-smoke` 只采集，`--revision 26.01` 或 `--revision 26.04` 仅在此模式可用。`audit_smoke.py` 仅接收显式给出的原始 SMOKE 采集 SHA，拒绝同场重复驾驶，允许同一部署在修复启动前错误后跨开发提交读取。`capture_commit` 和 `analysis_commit` 分列。`OUT` 应在缓存和实验档案目录外。

```bash
OUT=$(mktemp -d)
GROUP=D
PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" "$N/.venv/bin/python" -B experiments/audit_smoke.py "$GROUP" "$CAPTURE_SHA" --output "$OUT"
python3 -B experiments/check_package.py "$OUT/${GROUP}_SMOKE.zip"
```

历史开发回归脚本各自保留原任务依赖。如需重放 B01，需另提供授权的 A01R clocks/choices/tracks 三份 CSV 夹具。它们不随代码分发。运行 AE01 和这里的检查均不读取这些数据。

开发人员如持有 DE05 原始档案，可离线复核历史 12 场。`DE05_ARCHIVE` 是有 runs 子目录的原始根目录。`RELEASE_RETURN` 指向已解压的验收包。本工具只使用显式指定的旧输入，是独立的历史回归测试。学校正式运行不调用此脚本。

```bash
work=$(mktemp -d)
PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" "$N/.venv/bin/python" -B experiments/tests/recheck_history.py "$DE05_ARCHIVE" "$RELEASE_RETURN/locks/de05_smoke.csv" "$work/verified"
```
