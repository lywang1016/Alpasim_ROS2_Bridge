# C02 复现与隔离规则

## 1. 回传包独立复核

将压缩包解压到新目录，进入含 REPORT.md 的目录。无需 GPU、原始 ASL、场景和第三方库。

```bash
sha256sum --quiet -c SHA256SUMS
python3 -B code/step_C/online_c02/verify_return.py "$PWD"
```

检查器按清单拒绝缺项、额外文件和路径越界。从候选分项重建 S、Q 和排序，从逐帧事件及进度分母重建 U。它不能从摘要还原相机、逐点动态学或 3D 世界。后者用第 2–3 节的本机独立读回。

## 2. 本机环境和历史核验

需要研究仓库现有 `step_A`、`step_C`，独立原生仓库及其既有 Python 3.12 环境，g++、Linux、GNU time、Bash。版本及摘要见回传包 `provenance.json`。代码包提供 C02 和实际复用的 C01 文件。A 组只读使用 `native_run.py`、`environment.py`、`a_pilot`、`native-hooks.patch` 与配套锁定清单。A01R 的 `analysis_01/reproduce/tools/collect.py` 只为启动器提供私有网段分配。不要覆盖已有工程或带入外部副本。

以下命令要求已设置实际目录，全部使用绝对路径。

| 变量 | 指向 |
|---|---|
| `R`、`N` | Bridge 与独立官方工程根目录 |
| `W`、`F` | A01R_20261225_1025 和 C01_20261226_175154。保留 raw、audit、analysis_01、RAW_SHA256SUMS 及 C01 cache、result 和原 zip |
| `U`、`HF_HOME` | 原 USDZ 与本机现有 Hugging Face 缓存 |
| `P` | 一个全新的 C02 输出目录，须有磁盘空间且 Compose 可以访问 |
| `D` | 一个独立的全新工作目录。不得与本次已完成的记录混用 |

```bash
set -euo pipefail
mkdir "$P"
source "$R/step_C/online_c02/env.sh"
cd "$L"
bash check_local.sh
"$PY" -B -m step_C.online_c02.knots
```

`check_local.sh` 禁止联网、同步或安装包。它编译未经修改的 `span.cpp` 到 `$T/span.so`，运行组件测试、任务包三项核验、A01R 整体摘要核验及历史场景源重建。`G/history/PASS.json` 必须来自该次检查。`knots` 只统计原生记录支持，不用采样点疏密调整任何评分或标签。

## 3. 仅用已完成日志复核

令 `ARCHIVE` 为已完成的 C02 数据盘目录，与新的 `P` 分离。只链接其中 `runs`，复核落在新的 `P/reviews`、`D`。不得在此方式下运行 launch 或 batch。`post` 包含独立 CPU MPC 前缀复算，不启动 Edge、容器或仿真。

```bash
ln -s "$ARCHIVE/runs" "$P/runs"
for label in shadow-S2 C-S2 C-S4 C-S5 C-S1c C-S3; do
  "$PY" -B -m step_C.online_c02.validate "$label"
done
"$PY" -B -m step_C.online_c02.post A-S2 A-S4 A-S5 A-S1c A-S3 A-R1
"$PY" -B -m step_C.online_c02.post shadow-S2 C-S2 C-S4 C-S5 C-S1c C-S3
"$PY" -B -m step_C.online_c02.assemble
```

`validate` 从新会话 ASL、SDK 当前帧、执行器实测和重新打开的资产建立读回，不依赖历史 A 的未来自车。验证阶段另取历史非自车和历史位姿作见证，分别证明同记录世界和分叉位移。末节点没有同刻 controller_request，使用选择前封存的真 rig，对照 ASL 同刻的 EGO 车身中心。结果表位于 `$O`。A 的 `winner` 只是历史离线决策，实际 A 始终下发原选。

## 4. 另起一次开发验证时的入口

只在明确需要重新运行开发集时使用本节。重复第 2 节准备独立的 `P` 和 `D`，不要执行第 3 节的链接操作。使用已授权 Docker、NVIDIA 容器运行环境、已有镜像和权重。启动前独占一张空闲 3090 Ti，运行前按原生依赖锁核验。无额外下载，无并行场景。每个标签只允许一次成功采集，原生自动重试为零。

```bash
"$PY" -B -m step_C.online_c02.host_check
"$PY" -B -m step_C.online_c02.batch shadow-S2
"$PY" -B -m step_C.online_c02.post shadow-S2
"$PY" -B -m step_C.online_c02.batch C-S2
"$PY" -B -m step_C.online_c02.post C-S2
```

核实旁路未改选下发，实际 C 已有有效分歧、MPC 参考与状态分叉，检查两场 `gate.json`、`$X/fork`、`$X/eval` 后再继续。实测时前两场分别调用 `launch` 与 `validate`，与 `batch` 的顺序相同。S2 沿用显式 413211。其余场次读取旧会话已实现的随机种子并用同一 A 组注入点固定，不重复传入表示随机抽取的 0。原生 `force_determinism` 保持关闭。相同种子和首帧输入不保证生成相同候选。

```bash
"$PY" -B -m step_C.online_c02.batch C-S4 C-S5 C-S1c C-S3
"$PY" -B -m step_C.online_c02.post C-S4 C-S5 C-S1c C-S3
"$PY" -B -m step_C.online_c02.post A-S2 A-S4 A-S5 A-S1c A-S3 A-R1
"$PY" -B -m step_C.online_c02.assemble
```

每个会话单独保存 `setup`、`overlay`、`extension`、`live`、`native` 和 `trace`。启动器先检查前场门禁并预绑定时钟，真实碰撞或越界不触发重跑。Docker 结束后只移除本次 Compose 项目。保留原数据盘目录。为其他组复用截止只需 `clock.Clock` 与清单的时间字段，不传递 RecordedWorld。重新进入完整 A 时使用原 A 入口，不加载本扩展。

## 5. 成果表和打包

`$O` 是表格及小型证据的暂存区。回传包保留 `tests` 中的本批已执行记录，`REPORT.md` 和 `DEVELOPMENT_UPDATE.md` 是针对本批结果的人工复核。重新采集后须根据新数值撰写对应分析，不照搬本文档所附的实测结论。`verify_return.py` 可脱离原机运行，原机独立解压复核产物保存在回传包同级目录。

## 6. 复现小型证据和图表

在第 3 节或第 4 节的 assemble 后执行下列步骤。图表与摘要也能直接从回传包里相应 CSV 在独立副本上生成，图表需要 Matplotlib 和 Noto CJK 字体。

```bash
cp "$G/wide_spacings.csv" "$O/"
"$PY" -B -m step_C.online_c02.examples shadow-S2 C-S2 C-S4 C-S5 C-S1c C-S3
"$PY" -B -m step_C.online_c02.road_detail
"$PY" -B -m step_C.online_c02.summary "$O"
"$PY" -B -m step_C.online_c02.figures "$O"
```

`evidence.py` 和 `ship.py` 是本批审计与打包工具。前者还需要本批起止 Git 检查、任务包原件环境变量 `HANDOFF_ZIP`、两次独立读回记录、原生启动日志和现场验收记录。后者以暂存区和一个不含已有交付物的目录为参数，先验证再封包，再从全新目录解压独立复验。原生目录、`step_A`、C01 和原始批次的文件均不写回。


在 assemble 之后运行 `"$PY" -B -m step_C.online_c02.camera_check`，可从首决策 SDK 相机槽位对齐 ASL 中的曝光时刻，并复算 camera_check.csv。无需重新渲染。
