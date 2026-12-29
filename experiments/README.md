# AE01.1 运行与复核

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

## 不启动正式实验的检查

### 无有效输出时的记录

学校联合自检遇到单组的 PARTIAL 退出码 2 仍检查下一组，汇总后以 2 退出。启动器故障则中止，避免在异常的环境中继续启动。

D/E 的 `NO_VALID_OUTPUT` 属于驾驶结果。封存后按实际 ASL、原生回执、SDK、控制器账本和搜索树核对输入、首个未发控节点及最近一次成功发控。校验成功的前缀保留在 scenes.jsonl，valid 只表示记录可审计。没有下发的最后一次决策仍保留真实驾驶 RPC、选轨与优化开销。没有共同终点证据的官方分、全窗安全事件和缺少支持的指标均为空，整组 X 留空，checks.json 列出已观察到的分数数量。N/O 计入尝试成功取证的真实驾驶，P 排除缺标志场次，R 计一次，Q 不将其归为技术失败。每列在 field_audit.json 显示实际覆盖和分母，PARTIAL 不得录入正式成绩。已有驾驶失败不会被重试。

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

正常使用 `--smoke` 即可。发布验收调试时可用 `--collect-smoke` 只采集，`--revision 26.01` 或 `--revision 26.04` 仅在此模式可用。`audit_smoke.py` 仅接收显式给出的原始 SMOKE 采集 SHA，拒绝同场重复驾驶，允许同一部署在修复启动前错误后跨开发提交读取。`capture_commit` 和 `analysis_commit` 分列。`OUT` 应在缓存和实验档案目录外。

```bash
OUT=$(mktemp -d)
PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" "$N/.venv/bin/python" -B experiments/audit_smoke.py A "$CAPTURE_SHA" --output "$OUT"
python3 -B experiments/check_package.py "$OUT/A_SMOKE.zip"
```

历史开发回归脚本各自保留原任务依赖。如需重放 B01，需另提供授权的 A01R clocks/choices/tracks 三份 CSV 夹具。它们不随代码分发。运行 AE01 和这里的检查均不读取这些数据。

开发人员如持有 DE05 原始档案，可离线复核历史 12 场。`DE05_ARCHIVE` 是有 runs 子目录的原始根目录。`RELEASE_RETURN` 指向已解压的验收包。本工具只使用显式指定的旧输入，是独立的历史回归测试。学校正式运行不调用此脚本。

```bash
work=$(mktemp -d)
PYTHONPATH="$PWD/experiments:$PWD/step_A:$PWD" "$N/.venv/bin/python" -B experiments/tests/recheck_history.py "$DE05_ARCHIVE" "$RELEASE_RETURN/locks/de05_smoke.csv" "$work/verified"
```
