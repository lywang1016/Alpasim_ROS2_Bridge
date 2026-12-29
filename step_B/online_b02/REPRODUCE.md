# B02 复核与复现

## 只用回传包

需 Python 3.11 以上标准库。先将文件解到空目录。不要在解压目录中生成日志、图片或 Python 字节码，完整清单会把额外文件视为错误。

```bash
set -euo pipefail
zipfile=${BASE:?archive root}/B02_20261227_094233/B02_Closed_Loop_Return.zip
out=$(mktemp -d)
unzip -q "$zipfile" -d "$out"
(cd "$out" && sha256sum --quiet -c SHA256SUMS)
python3 -I -B "$out/code/step_B/online_b02/verify_return.py" "$out"
```

程序核对全清单、时钟、会话隔离、指令与参考误差、证据关联、风险阈值、S/Q 和并列、同状态重排、原生 U 截止规则、连续接触、TTC、匹配窗口与尝试数。它依赖表中给出的原始距离、首触 tick、动力学及进度项。复算原始几何和原生指标要用本地重型文件。回传目录 `handoff` 是原始任务输入，`code/step_B` 是执行版本。`code/runtime_only` 是独立只读运行树，`span.so` 不随包，按 `bundle.py` 编译。`code/native_overlay.patch` 是相对官方版本的审计差异，启动器自动生成运行副本，勿在官方仓库应用此文件。

## 本机原始数据离线复核

从实际 Bridge 工作区运行。`code` 保留研究源码、历史接入辅助代码、评分模块和版本摘要，不能替代原生 checkout、镜像、资产、权重、历史 A/C 数据与完整运行目录。无需联网或安装依赖。本机使用已锁定的官方 .venv、g++、Shapely 2、SciPy、Matplotlib 和 Noto CJK 字体。模块导入路径见 env.sh。Python 脚本均不写 pyc 文件。

```bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export BASE=${BASE:?archive root}
export N=${N:?official checkout} U=${U:?USDZ cache}
export HF_HOME=${HF_HOME:?model cache}
export BATCH="$BASE/B02_20261227_094233"
export D=$(mktemp -d)
bash step_B/online_b02/replay.sh
python3 -I -B step_B/online_b02/compare_replay.py "$BATCH" "$BATCH/return" "$D" "$D/compare.csv"
```

`replay.sh` 在空暂存目录生成独立重放结果，运行证据按原路径读取。复用 A01R_20261225_1025、C01_20261226_175154、B01_20261227_001003、C02_20261226_192709。复核 678 个历史节点和全部新会话，重新读取 ASL 和 SDK，复算几何、评分、MPC、考核事件和共同窗 U，最后比较关键 CSV。`compare_replay.py` 在同机、同软件和字体环境逐文件复查所有逐场表、合并分析表、图和 RESULTS.md。attempts.csv 的作业目录按实际链接目标比较。图可用 `"$N/.venv/bin/python" -B step_B/online_b02/figures.py "$D/out"` 从重建后的 CSV 重画。

### 新批次的操作顺序

仅用于另行授权的新实验，以下命令会真实使用 GPU 和 Docker。原始归档不能用作新输出。按 `provenance.json` 固定官方 HEAD、Edge 快照、SDK 与镜像，使用项目实际工作树和上面的 BASE、N、U、HF_HOME。预检还会检查给定 B02 任务包、预存的两个回传包和历史源码摘要。GPU 须可独占，USDZ 与模型需已在本机。未设置下载或自动换卡。

```bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export D=$(mktemp -d)
export P="$BASE/B02_$(date +%Y%m%d_%H%M%S)"
source step_B/online_b02/env.sh
bash "$Q/preflight.sh"
"$PY" -B -u -m step_B.online_b02.batch shadow-S2 B-S2 B-S4 B-S5 B-S1c B-S3 >"$G/batch.log" 2>&1
```

每次启动都新建 run-时间戳目录。技术验收不读取最终 U 作为放行条件。若原生运行已封存而读回失败，只在排除问题后重新执行 `python -m step_B.online_b02.validate <label>`。若原生运行因局部道路未知退出，先运行 `"$PY" -B -m step_B.online_b02.mask_audit "$failed_job"`，只对同类且能重建的失败使用此入口。保留失败目录、错误和缺口，按任务约定决定技术重试。以未通过的标签为起点继续连续子序列。禁止根据低分、驾驶失败或是否改选挑选会话。触发新的未知情形须单独调查，禁止循环筛选。

```bash
for label in shadow-S2 B-S2 B-S4 B-S5 B-S1c B-S3; do
    for module in post cache_check exposure; do
        "$PY" -B -u -m "step_B.online_b02.$module" "$label" >"$T/$module-$label.log" 2>&1
    done
done
"$PY" -B -m step_B.online_b02.exposure A-S2 C-S2 A-S4 C-S4 A-S5 C-S5 A-S1c C-S1c A-S3 C-S3
bash "$Q/tables.sh"
"$PY" -B -m step_B.online_b02.evidence
```

本批每场通过 gate 后即在独立 CPU 进程执行已封存会话的后处理，可能与另一场运行重叠。驾驶任务始终串行。`post` 使用的记录交通重排仅用于诊断。首个 S4 的 19 个有效区间和后续未知节点单列，重试时未改版本、输入协议和掩码阈值。原生 `force_determinism=false`，重跑可能产生不同候选、几何覆盖或驾驶事件。

报告和开发记录需根据新数据独立撰写。将 `REPORT.md`、`DEVELOPMENT_UPDATE.md` 放在本次 O 中，再运行 `"$PY" -B -m step_B.online_b02.pack "$O" "$D/B02_Closed_Loop_Return.zip"`。工具验证本批要求的完整六会话规格，在新目录从 ZIP 解压核对。缺失场次须据实给出缺口，不能把缺失包装成通过。

### 本次 S1c 收尾记录

运行期间宿主的批处理命令和若干等待中的分析进程以 143 退出，原因未确认。原生 S1c 容器仍在计算，启动器未再次执行。首段仍保存在该作业的 gpu.csv、occupancy.csv、launch.log。独立监测进程以 1 秒间隔记录 `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu`，另查运行进程。`recover.py` 针对该次宿主异常，核实项目归属、Compose 摘要与设备，等待 runtime 自然结束，检查 native ExitCode、末步、原生日志，再收尾同一 Compose 项目的其余服务。沿用原 A 的 native_run.evidence，保留全部运行时挂载和原始 ASL。`tests/s1c_recovery` 与 `tests/B-S1c` 提供原始采样、恢复采样、容器退出和时长依据。此异常收尾脚本不用于正常复现。
