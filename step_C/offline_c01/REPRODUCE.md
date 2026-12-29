# C01 复现与字段约定

## 一、独立读回

在解压后的回传根目录运行。推荐使用 provenance.json 中相同的 Python 3.12 和 NumPy 版本。只需 Python 3.11 以上及 NumPy。跨平台的最后几位浮点文本可能不同，校验器会对字节差异报错。解压目录应保持原样，外部日志请另存。

```bash
sha256sum --quiet --check SHA256SUMS
python3 -B code/step_C/offline_c01/verify_return.py .
```

`verify_return.py` 首先核对文件集合和 SHA，再用 `allow_pickle=False` 读 inputs，按 `tests/a01r_index.csv` 原序调用同版 replay，向系统临时目录复写两表并比较摘要。逐行校验 signals 的键、微秒、未知值、原始距离、缓冲与事件，独立回算配对、首次时间、观测窗口计数并核对约束与图。需要原始几何时执行下一节。SHA256SUMS 覆盖除清单本身外所有文件。压缩包摘要在交付消息中。

## 二、从原始日志开始

读回包路径可从 provenance.json 提取。Bridge 和原生版本锁定，保留现有工作树。使用本机已有原生虚拟环境，无需安装或同步依赖。需要 bash、git、tar、GNU time、coreutils、g++ C++17、Noto Sans CJK 字体。记录的 A01R 目录须含 raw、原始清单、analysis_01/reproduce 及历史工具。原始 SDK、ASL、场景和本机软件环境不随结果重复交付。

下例在回传根目录运行。需提供原任务包和 BEV01 回传包。跨机时按实际挂载点设置 R、N、W、U、KIT、Z。P 必须是仓库、任务包、批次与资源缓存之外的全新绝对路径。运行器会拒绝现有目录。若原始数据包含符号链接，需要原有指向仍然有效。

```bash
set -eu
RETURN_DIR=$PWD
read_source() { python3 -B -c 'import json,sys; print(json.load(open("provenance.json"))["paths"][sys.argv[1]])' "$1"; }
export R=$(read_source R) N=$(read_source N) W=$(read_source W) U=$(read_source U)
export KIT=$(read_source KIT) Z=$(read_source Z)
export L="$RETURN_DIR/code/step_C/offline_c01"
BASE=$(mktemp -d "$(dirname "$W")/C01_repeat_XXXXXXXX")
unzip -q "$KIT" -d "$BASE"
export K="$BASE/C01_A01R_Offline"
export P="$BASE/first"
bash "$L/run.sh"
cmp "$P/result/lock.json" "$RETURN_DIR/lock.json"
cmp "$P/result/summary.csv" "$RETURN_DIR/summary.csv"
```

`run.sh` 显式归档 Bridge 对象 `6220d802902bef2937bbeabe231c38a0bcde2b9e` 中 step_A 到独立工作区，以 `PYTHONPATH` 指向该副本、A01R 的复现源码及本目录适配器。先检任务包摘要和 46+3 项测试。第一次从本批次选 S1c-0、S2-5、S4-6、S5-44、S4-176 打通，再扫描全量。`audit_dynamics.py` 单列水平速度模长代理。`compute.py run` 使用当前有符号速度、转角和纵向执行器实测值。`lock.json` 写入后再运行历史对照、单独恢复原生矢量、标量重算、直接落格、遮蔽、置换、汇总和作图。中间 pickle 由本机历史工具在空目录生成，仅供本次独立复核，回传不含 pickle。输出在 `$P/result`，九张图在 `$P/workspace/gate/figures`，测时和运行日志在 `$P/workspace/work`。

可在原任务包目录独立重跑原版 CLI。仅 `helpers/replay.py` 的同名副本在仓库内，不复制原始身份索引进仓库。

```bash
PY="$N/.venv/bin/python"
(cd "$K" && "$PY" -B helpers/replay.py "$P/result/inputs.npz" "$BASE/manual")
cmp "$BASE/manual/decisions.csv" "$P/result/replay/decisions.csv"
cmp "$BASE/manual/candidates.csv" "$P/result/replay/candidates.csv"
```

本次独立复现用了第二个空目录，全批从头读回。复测也可按下列命令重新组包。报告为固定批次的人工分析，换数据或变更算法后必须重新编写。打包收集时间和工作树信息，要求原始路径、版本和既有 step_A 状态与历史绑定一致。不要为了通过检查改动工作树。仅复核科学结果时无需组包。

```bash
P="$BASE/second" bash "$L/run.sh"
export D="$P/workspace" O="$P/result" X="$P/cache" PY
export T="$D/work" G="$D/gate" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 CUDA_VISIBLE_DEVICES=""
"$PY" -B "$L/bundle.py" "$BASE/package" "$BASE/second" "$RETURN_DIR/REPORT.md"
```

首轮开发时运行器按相同阶段分段执行，独立工作区在临时目录，主结果和缓存单独落数据盘。补充的相对运动和去进度对比表从第二轮读取。各阶段资源分开列示。目录、原始绑定、两仓摘要、各次配置、SDK/ASL 误差、软件版本及上游源码对应关系见 `provenance.json`，独立重复差异规则见 `tests/repeat.json`。

## 三、数值契约

- 联合键为 `run,step,t0_us,idx`。step 和 idx 从 0 开始，保留 SDK 编号。tick 为 1…64，未来时间等于 t0_us 加 tick × 100000。R1 单独成组。时间戳即使与 S2 相同也不横向拼接。
- `inputs.npz` 使用压缩 NumPy。N=1056，run 为 Unicode，step、t0_us、edge_idx 为 int64，其余 float64。`v0,delta0,a0` 各 [N]，单位 m/s、rad、m/s²。缺失执行器应传 None，本批无缺失。`poses[N,6,64,3]` 为 t₀ 后轴系 x、y、yaw，单位 m、m、rad，X 前 Y 左。`advance[N,6]` 为中心投影净进度 m，失败个体 NaN。`obs,road[N,6,64]` 为格心欧氏净距 m，已证实超范围才取 10、2。掩码未知写 NaN。输入仅有上述 11 个键。
- `states_routes.csv` 保存 SDK SHA、姿态最大欧氏误差 m 和相对旋转角 rad、三个输入、速度交叉读数、交接标志、时钟及路点覆盖。`*_before_drive` 是 ASL 记录顺序差，正数说明消息在 drive 前，非时间差。`individual_issues` 按 0…5 排列。共同参考为六条有符号净进度中位数与 0 的较大者。投影沿收到的有序单支折线进行，首段方向、有限前缀与约 4 m 间隔作输入检查。出界、歧义或过短不外推，不挑选对某候选更有利的分支。
- `replay/decisions.csv` 和 `replay/candidates.csv` 是未改动 v1 适配器表。`first_c/r` 指规划缓冲首帧，0 为完整且无触发，缺分空白。原始 progress 缺失留空，progress_term 对六条均为 0。q 是加权品质，Q 是含 F/V 的排序量。等分先看 Q、再保留 Edge、最后小编号。F=0 不删行。全风险仍选一个。`S` 不进入评价标签。
- `coverage.csv` 一行一决策。`observed_ticks` 为有实录交通的未来帧数，`obs_valid_bits` 是该批六条共同的时间掩码。地图有效数、观测位姿数均按 6×64 查询计。类别和 partial、degenerate 按滑动窗口中的对象帧计，有重叠。`mode` 为状态来源，`road_source` 为道路来源。`outside_sign=unknown` 说明没有可判的面外符号。
- `signals.csv.gz` 一行一候选一时刻。obs_mask 和 road_mask 的 0 表示该层可算，1 为尾窗，2 为有效期缺对象，3 为搜索域超图，4 为邻近目标退化，5 为地图范围不足，6 为局部高度或锚点不足，7 为路段跨层歧义，8 为未证实的端点延伸。本批实际只有 0 和交通 1。`*_cap` 标记超出精确查询范围，等于上限但未截断时不置位。raw 为共格，buffer 为距离 ≤0.50 m。`full_box_obs_m,box_edge_m` 单列连续矩形净距，物理碰线为 0。`end_warning,center_cross,possible_outside` 是端点邻近、中心跨线和跨线后离线疑点，不构成道路面标签。
- `nearest_o/r` 为上限内同层原格最近对象或边线，`box_target/rail` 为全矩形连续查询来源。`O001` 起按会话内交通 ID 排序映射，edge_0000 起取地图道路外缘数组下标。并列最小取一个可复现命中。`native_target/edge` 仅标识原生触发来源，同时接触对象全列在 `contact_objects.csv.gz`。`native_nearest_xy` 是原生二维投影最近距离，可能跨高度，不能替代三维相交。CSV 空白或 NA 表示无可用数值，短横线表示空集合或无上限内对象。尾窗已观测 H 保留，未见接触记 ?。静态地图可查满 64 帧。
- `candidate_events.csv` 逐计划汇总各层首触与掩码。`vector_check.csv` 逐键对比新旧判据。`paired.csv` 仅列完整可排的决策，原生 obs/road/union 与 raw、buffer、box 分开，时间单位秒。新减原时差仅对二者均触发计算。`case_review.csv` 列主分析逐行原因及去进度诊断。`contact_context.csv` 是 56×6 次首触，目标位置相对候选中心，速度取首触前 100 ms 差分，投影到首触时的候选航向，非旋转系位置导数。
- `summary.csv` 的 eligible / complete / scored / missing 各自对应范围内索引、足窗、实际选择及缺失。改选率、转移及两端均值只对可配对行。`observed_*` 只统计已见触发，尾窗分母为零的比率和均值均 NA。`progress_pairs` 才是进度共同可用分母。时间的 edge_mean、win_mean 是各自条件均值，比较时用 paired_delta 与 both。`decomposition.csv` 的 FP/FN 是相对 starting 判据的差异，不能当作真实事故。
- `diagnostics.csv` 以候选为行。`*_peak` 是 v1 无量纲最大限值比，`*_tick` 为首次达到正峰值的帧，无正需求为 NA。V 为超出 1 的最大量，沿用原容差。`first_fail` 只看帧 1，`later_fail` 为之后任一帧，`accel_start` 的两项对应帧 1、2。`v_error` 为首区间反解速度减当前有符号速度。`low` 指 |v₀|<1 m/s。`proxy_F` 使用随包的速度模长诊断，`no_initial_F` 保留有符号速度但去掉两执行器初态。所有去项试算均与正式排序隔离。

```text
inputs.npz          81292e5b608971581ecfc4f91678ff45dcc4733b2cc3687eccd8646b87493d60
replay/decisions.csv  1bc5691c50ef0d5e804298e2428ec0296ae78ef53ae6ff41481c48c717984c9d
replay/candidates.csv aefa2ced8f86251e1ae4c575c70365b283ee19db50cb8918a9c742d7ceb97e89
RAW_SHA256SUMS       f52fee1b686426387c0ac80e930fdf1df2f77097721db6266cd7cbb49d8ab120
```
