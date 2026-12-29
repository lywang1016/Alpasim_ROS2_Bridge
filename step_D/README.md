# Step D · 历史交通外推下的路径与速度优化

## AE01.1 正式入口 · DE07 进度与 DE06 终选

D 从当前及过去两秒的 21 帧独立做恒速度外推，不加载记录未来或 B 的结果。先按 F、S₂、Q 六选一，原选优先、索引破平。再按原条件触发 STOMP R2.7，使用 S–T E02.2 调速。原始 P 与完整可信的优化时序共享这份 BEV，按 F、S₂、Q 终选，同分保 P，其余保留生成顺序。

[DE07 规划进度](../experiments/README.md#de07-规划进度) 在筛选前冻结六条原始候选的车身中心 XY 弧长中位数。优化、停车与制动按 6.4 秒内实际走过的弧长复评，沿用这一基准。

0.5 m 缓冲触碰、原始障碍重叠和道路越界分开记录，已知风险参与评分。优化无解时仍保留 P。仅在普通池全 F=0 时按真实初态尝试受约束减速。若仍全不可行，仿真中下发最高分参考并标记 `all_F0`。终点只诊断。未知输入不能当作净空。共享实现见 [DE06](../step_E/online_de06/selection.py)。

从[仓库根目录](../README.md)使用 `bash experiments/setup_school.sh` 完成一次初始化。以下命令依次为计划、两版开发小样和该组正式 441 场，按需单独选择。正式结果为 `D_441_Return.zip`。版本、续跑与核验见[部署说明](../experiments/README.md)。

```bash
bash experiments/run_full.sh D --dry-run
bash experiments/run_full.sh D --smoke
bash experiments/run_full.sh D
```

用[测试与独立复核命令](../experiments/README.md)检查部署和 MPC 实收。开发包在 `<archive>/SMOKE/<采集SHA>/D/analysis/<分析SHA>/D_SMOKE.zip`。旧包按各自部署版本读回，旧 `NO_VALID_OUTPUT` 不改写。DC–DF 退出报告，兼容位为 null。开发小样不计正式成绩。

---

## 历史开发与复现记录

以下为当时的版本、结论和开发命令。学校正式运行以上述 AE01 入口为准。

[online_de03/entry.py](online_de03/entry.py) 只从 B02 会话获取当前父计划和唯一预测快照。每场独立预热 20 帧。入口接收已提交的本步后轴、六条 SDK 轨迹及实测状态。沿用 B01 世界平面恒速预测和 S v1，由 [共享实现](../step_E/online_de03/README.md) 按道路条件决定是否调用 R2.7，再在同一个快照上运行一次 E02.2。MPC 始终通过原生参考轨迹接收结果。

运行时包只保留时钟、静态地图、当前帧、历史、快照、栅格、评分与优化依赖。D 不加载交通回放类。仿真器负责推进记录交通，提交端只传当帧 ID、位姿、尺寸及语义。独立读回在封存后重建历史、复算当前输出，并单列记录未来诊断。

- 在 Bridge 根目录运行 `bash step_E/online_de03/run.sh new` 会先执行 E 再执行 D。两组使用相同的五场顺序与评价截止点。
- 在已有批次的 `P` 和 `D` 环境下运行 `bash step_E/online_de03/run.sh resume` 会跳过已完成的场景。`bash step_E/online_de03/run.sh audit D-S2` 只复核指定原始会话。
- [prefix.py](online_de03/prefix.py) 用 B02 首场验证缺帧、重复帧和未来后缀变更。完整前置条件、证据文件和复现方式见 [共用说明](../step_E/online_de03/README.md)。

## DE04 · S v2

[因果输入与批次顺序](online_de04/protocol.py) 采用独立版本。[运行与独立验收](../step_E/score_de04/README.md)说明分组、场景、输入隔离和逐帧证据。保留上述 v1 复现入口。

## DE05 · 统一道路缓冲判据

[十二场白名单](online_de05/protocol.py)规定按 S5、S4、S2 顺序各执行 B、C、D、E。D 延用因果外推和按需优化，禁止载入记录未来源。 运行入口见 [DE05](../step_E/score_de05/README.md)。
