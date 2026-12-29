# Step E · 单条获选路径的 STOMP 空间优化与 S–T 调速

## AE01.1 正式入口 · DE07 进度与 DE06 终选

E 只向规划器开放本场记录中的非自车未来，不读取未来自车或 C 的结果。先按 F、S₂、Q 六选一，保留原选优先和索引破平。按原条件调用 STOMP R2.7，使用 S–T E02.2 调速。[DE06](online_de06/selection.py) 在分支缩减前保留全部完整可信时序，与原始 P 在同一环境下按 F、S₂、Q 终选。完全同分保 P，其他同分按生成顺序。

[DE07 规划进度](../experiments/README.md#de07-规划进度) 在筛选前冻结六条原始候选的车身中心 XY 弧长中位数。优化、停车与制动按 6.4 秒内实际走过的弧长复评，沿用这一基准。

0.5 m 缓冲触碰与原始道路和障碍接触分开记录。已知风险进入评分，未恢复的触线不再单独淘汰 P 或优化轨迹。未知地图不能当成可通行。正常无解时 P 仍参与。仅在普通池含 P 全 F=0 时按真实初态尝试受约束减速。仍全不可行时仅在仿真中下发最高分参考并标记 `all_F0`。终点只诊断。

从[仓库根目录](../README.md)使用 `bash experiments/setup_school.sh` 完成一次初始化。以下命令依次为计划、两版开发小样和该组正式 441 场，按需单独选择。正式结果为 `E_441_Return.zip`。版本、续跑与核验见[部署说明](../experiments/README.md)。

```bash
bash experiments/run_full.sh E --dry-run
bash experiments/run_full.sh E --smoke
bash experiments/run_full.sh E
```

按[离线测试和独立复核](../experiments/README.md)检查完整候选与 MPC 实收。开发包在 `<archive>/SMOKE/<采集SHA>/E/analysis/<分析SHA>/E_SMOKE.zip`。旧包按各自部署版本读回，旧 `NO_VALID_OUTPUT` 不改写。DC–DF 退出报告，兼容位为 null。开发小样不计正式成绩。

---

## 历史开发与复现记录

以下为当时的版本、结论和开发命令。学校正式运行以上述 AE01 入口为准。

## DE03 原生闭环

[online_de03](online_de03/README.md) 提供 E 的记录交通入口、D/E 共用的按需 R2.7、E02.2 调速、原生控制接管与独立复核。每个实际控制节点只优化 S v1 选中的一条计划。末节点只诊断。D 的因果入口见 [step_D](../step_D/README.md)。历史 E01、E02 的离线对照继续使用各自的复现命令。

在 Bridge 根目录用 `bash step_E/online_de03/run.sh new` 创建新的十场开发批次。只校验已有回传包时，在该包的解压目录使用 `python3 -B verify.py`。运行、断点继续和原始数据核验见 [DE03 说明](online_de03/README.md)。


## E02 离线验证

[st_e02](st_e02/) 提供 D、E 共用的固定路径速度规划器。E 读取 C02 的非自车记录交通，D 使用 B02 的至多 21 帧历史重建恒速外推。两组共享冻结的 R2.7 路径、S v1 评分、搜索预算和接纳规则。该入口只做离线分析。

在 Bridge 根目录用 `bash step_E/st_e02/reproduce.sh` 复现。需要 E02_ST_Speed.zip、E01_R2_STOMP_Return.zip、原生 Python 环境、R2 最终目录、上游批次及 USDZ 缓存。可用环境变量 `E02_OUTPUT` 指定新的结果目录。主跑前完成输入绑定、单元测试、小批和确定性检查，主跑按 E、D、E 追加、D 追加排序。封存后才加载独立审计器。完整性检查与研究目标分别报告，原任务检查器在原生道路失败时返回 1。

已解压的反馈包可在包根运行 `python3 -B verify.py` 和 `python3 -B audit/check_return.py tables/gate.csv`。详细格式、异常和闭环前限制见包内 REPORT.md 与 REPRODUCE.md。该版本未接入原生执行器。

## E01-R2 离线复现

在 Bridge 根目录使用现有官方环境。以下命令先执行单元测试，再按固定会话重做历史对照、五场主评、S5 追加种子和独立核验。脚本仅查询本机缓存，在新目录写入数据，不会启动闭环。

```bash
bash step_E/run_e01.sh test
bash step_E/reproduce_r2.sh
```

[复现入口](reproduce_r2.sh) 接受新目录 `R2_OUTPUT` 和并发数 `WORKERS`，默认使用本机数据根下的新时间戳目录和 10 进程。依赖 E01 历史封存批次、对应 C01/C02/B02/A01R 输入、原 USDZ 和 Downloads 中的 E01_R2_STOMP.zip。详见[共用研发记录](docs/DEVELOPMENT.md)及回传包 REPRODUCE.md。

D、E 共享 [R2.7 求解器](stomp_r2/solve.py) 及[冻结参数](docs/r2_config.json)。由 `prepare.rebuild` 返回父曲线与原始位置对应，`optimize` 接收曲线、当前所选几何、静态场景和确定种子。返回迭代记录、空间路径、障碍层及道路层。路径参数为弧长，64 个对应位置仅用于几何对齐。原生判定与转向诊断在路径封存后单独执行。第 9 项尚未进入 S–T。

验证已解压的回传目录可运行 `"$HOME/projects/alpasim_official_edge/.venv/bin/python" -B step_E/verify_r2.py "$RETURN"`。第二个可选参数指向数据盘的 final 目录，可重查两套几何掩码。

## E01 历史实现

E01 使用 C02 与 B02 已经发控的获选轨迹，在各自决策状态下离线修改几何形状。第一阶段的共享实现位于 [path_cost](path_cost/spatial.py) 和 [stomp_e01](stomp_e01/search.py)。D 可直接导入，E 和 D 的地图与观测由各自上游提供。[开发记录 v0.13](docs/DEVELOPMENT.md) 保留已通过的 A/B/C 证据和第 9 项进展。[空间代价](docs/PATH_COST.md) 及 [A 组约定](../step_A/docs/protocol.md) 给出边界。S–T 与闭环执行尚未开发。

## E01 原版复现

使用已经安装的官方 Python 3.12、NumPy、SciPy 和系统 C++17 编译器。完整回放还使用官方 eval 与 alpasim_utils、现有 A/C 离线读取依赖、Shapely 2、Matplotlib、Noto Sans CJK 和历史 USDZ。所有输入只读。不要在既有批次上重跑。

```bash
cd "$HOME/projects/Alpasim_ROS2_Bridge"
export PY="$HOME/projects/alpasim_official_edge/.venv/bin/python"
bash step_E/run_e01.sh test
# 一次运行全部步骤，需保留 Downloads 中的原始 E01 任务包
bash step_E/reproduce_e01.sh
```

[完整入口](reproduce_e01.sh) 自动建立独立的 E01_时间戳 目录，识别 C01、C02、B02 和 A01R 的已封存会话。可用环境变量 `BASE`、`U`、`N`、`ZIP` 指定数据根、USDZ、本地官方工程及任务包，`OUTPUT_ROOT` 必须为新目录。历史清单记录的绝对路径需与本机一致。输出中 `analysis/input` 是准入清单，`full` 是主种子结果，`sensitivity` 仅含 S5 的另外四次，`analysis/audit_*` 为独立复核，`results` 含可离线校验的表、案例和图。附带报告中的实测数值及环境日志只描述对应批次。

单步调试可用 `bash step_E/run_e01.sh check`、`smoke`、`full`、`sensitivity`。后三者各自写入新子目录，`full` 需要同一输出根的 `smoke`。真实数据分析须先运行 [预检](stomp_e01/precheck.py) 验证 ASL 身份、尺寸、时钟及实例，推荐使用完整入口。`check` 仅核对封存文件，不能替代实例核验。

## D、E 共用接口 v1

```python
from step_E.stomp_e01.parent import fit
from step_E.stomp_e01.layers import Scene
from step_E.stomp_e01.search import optimize, seed_for

parent = fit(rear_xy_yaw)
scene = Scene(mp, rig, dims, offset, static_poses, static_sizes,
              parent_u=unique_arc, rear_z=rear_heights)
result = optimize(parent, scene, seed_for(scenario, step, 0))
```

- 计划在当前后轴固定坐标系，X 前 Y 左，米和弧度。`fit` 输入原选的 64 个未来后轴姿态，不含起点。`Scene` 需要 `layers.Map`、世界系 rig 的 xyz 与 xyzw 四元数、车身长宽高、车体固定偏置、当步语义静态框及其尺寸。`unique_arc` 来自 `parent.at` 去重，`rear_heights` 对应起点和原始后轴局部高度。具体见 [replay.evaluate](stomp_e01/replay.py)。
- `result.zero` 与 `result.best` 分别为同一次重建的对照和最终接纳结果。`.path` 保存父弧长 u、新弧长 s、后轴、航向、曲率与法向偏移。`.layers` 提供原始栅格和连续净距、有效性及道路疑点。调用方必须保留父计划身份，并处理 `step_E.path_cost.Rejected`。未知、失败或冲突未解除均不得宣告安全。
- 搜索不读取时序、动态预测、原生分数或未来状态。独立核验在新进程运行 [audit](stomp_e01/audit.py) 和 [vector_check](stomp_e01/vector_check.py)。路径不具备执行时间参数。`verify_return.py` 只需 Python 3.11+ 与 NumPy，可在独立目录重建表并检查封存结果。

## DE04 · S v2

[按需路径搜索和速度接纳](score_de04/runtime/online_de03/conditional.py) 采用独立版本。[运行与独立验收](../step_E/score_de04/README.md)说明分组、场景、输入隔离和逐帧证据。保留上述 v1 复现入口。

## DE05 · 统一道路缓冲判据

[构建、验收与复现说明](score_de05/README.md)记录道路缓冲触碰的统一判据、历史固定池复核及十二场开发批次。DE04 的复现入口和原始结果保留。
