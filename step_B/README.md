# Step B · 当前和历史 BEV 轨迹选择

## AE01.1 正式入口 · DE07

当前与过去两秒共 21 帧，恒速度外推，S v2 六选一。采用 [DE07 规划进度](../experiments/README.md#de07-规划进度)，按原六条车身中心 XY 弧长的中位数冻结基准。保留 DE05 道路缓冲判据。全不可行时仍保留原六条中的胜出者。禁用记录未来读取入口。

从[仓库根目录](../README.md)使用 `bash experiments/setup_school.sh` 完成一次初始化。以下命令依次为计划、两版开发小样和该组正式 441 场，按需单独选择。正式结果为 `B_441_Return.zip`。版本、续跑与核验见[部署说明](../experiments/README.md)。

```bash
bash experiments/run_full.sh B --dry-run
bash experiments/run_full.sh B --smoke
bash experiments/run_full.sh B
```

---

## 历史开发与复现记录

以下为当时的版本、结论和开发命令。学校正式运行以上述 AE01 入口为准。

[B01 离线选择](cv_b01/README.md)固定 A 的自车状态、当前路线、控制初值和六条原始候选，已在五个开发场景和一次重复会话验证。[B02 原生闭环](online_b02/README.md)在 S2 旁路检查后，使用独立会话完成 S2、S4、S5、S1c、S3 的在线六选一与 MPC 接管。两者使用同一恒速度外推和 S v1。共用 [A 组评价约定](../step_A/docs/protocol.md)。[开发记录](docs/DEVELOPMENT.md)保留阶段验收依据。

## B02 闭环复核

[复现步骤](online_b02/REPRODUCE.md)列出解包自检、用本地原始日志离线重放和新会话启动三种入口。[源码定位](online_b02/source_trace.md)说明如何隔离已提交的实例历史与记录未来，如何验证 MPC 实际消费的参考。[表格说明](online_b02/TABLES.md)区分计划风险、完整驾驶事件和官方内部计分窗。B02 为本地开发验证，正式实验待运行。

## B01 离线复现

在 Bridge 根目录设置 `N`、`W`、`F`、`U`，分别指向原生 AlpaSim 工程、A01R 批次、C01 批次和 USDZ 目录。默认使用 `$N/.venv/bin/python`。原始结果只读。下面的 `OUT` 和 `CHECK` 是两个尚不存在的绝对路径，`C02_RETURN` 是已有 C02 解包目录，内含 `clocks.csv` 等表。

```bash
bash step_B/cv_b01/run_a01r.sh "$OUT"
bash step_B/cv_b01/checks/verify.sh "$OUT" "$C02_RETURN" "$CHECK"
```

第一条命令用 g++ 编译 C01 的栅格核并在原生 Python 中运行测试。预测阶段只把已观测实例、当前候选和当步状态传给选择器。读出 ASL 的世界系箱体中心后，用同 ID、同类别最近至多 21 帧连续观测估速。每步生成一份 64 帧共享预测。写入 `forecast/sealed.json` 后，独立进程才用记录交通进行评价，生成 `assessment/`。末节点只做诊断。

第二条命令只复核已封存的 B01 批次。它使用原生 NumPy、SciPy、Shapely 2、Matplotlib 和本机中文字体。`checks/replay.py` 阻断完整世界访问并逐步对照 SDK 与预测。`inputs.py` 重读静态地图、ASL、控制器和原选。`metrics.py` 复核排序、首触时距和错判。`pixels.py` 独立将像素中心变换至箱体坐标系。`examples.py` 与 `figures.py` 输出案例和图。复核结果在 `diagnostics/`、`examples/` 和 `logs/`，不会写回已有批次。

## 使用边界

这批记录含理想的仿真实例 ID 和经过原生平滑的交通轨迹。已观测的图外目标仍参与预测，当前缺席的目标不补齐。六条候选共用一个当前后轴固定坐标系，X 向前、Y 向左。沿用 C 的时钟、0.25 m 栅格、路缘代理和 S v1 的 0.5 m 安全层。固定候选重排、几何风险与实际闭环事件分别报告。不得用离线选择推算闭环 U 或改写历史结果。

## DE04 · S v2

[纯选择与原始消息下发](online_de04/pure.py) 采用独立版本。[运行与独立验收](../step_E/score_de04/README.md)说明分组、场景、输入隔离和逐帧证据。保留上述 v1 复现入口。

## DE05 · 统一道路缓冲判据

[输入隔离核验](online_de05/audit.py)检查 B/D 的因果输入截止、C/E 的记录未来和 B/C 原样下发。B 继续使用 `online_de04/pure.py`，外推和障碍判据不变。 运行入口见 [DE05](../step_E/score_de05/README.md)。
