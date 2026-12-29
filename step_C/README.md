# Step C · 真实未来 BEV 轨迹选择

## AE01.1 正式入口 · DE07

使用记录非自车未来的允许窗口，S v2 六选一。[DE07 进度补丁](online_c02/progress_runtime.patch) 用原六条车身中心 XY 弧长的中位数冻结基准，不依赖导航投影。保留 DE05 道路缓冲判据。全不可行仍在原六条中终选。无未来自车输入。

从[仓库根目录](../README.md)使用 `bash experiments/setup_school.sh` 完成一次初始化。以下命令依次为计划、两版开发小样和该组正式 441 场，按需单独选择。正式结果为 `C_441_Return.zip`。版本、续跑与核验见[部署说明](../experiments/README.md)。

```bash
bash experiments/run_full.sh C --dry-run
bash experiments/run_full.sh C --smoke
bash experiments/run_full.sh C
```

---

## 历史开发与复现记录

以下为当时的版本、结论和开发命令。学校正式运行以上述 AE01 入口为准。

用记录交通的未来真值 BEV 对同一批候选排序，作为理想信息参照。独立记录未来掩码和有效时域，不使用未来自车执行轨迹。

[C01 固定六候选离线重排](offline_c01/README.md) 已在 A01R 的六次会话完成数据读回和独立复算。入口包括 [运行与核验](offline_c01/REPRODUCE.md) 和 [开发文档更新建议](offline_c01/DEVELOPMENT_UPDATE.md)。C01 只做固定输入回放。

本组的实现、配置、测试和运行说明均在本目录维护。固定候选回放与重新闭环分开报告。共用 Bridge 仓库 `step_A/docs/protocol.md` 中的 A 组评价约定，不得改写其他组历史结果。

[C02 在线真实未来 BEV](online_c02/README.md) 在原生 runtime 中复用固定交通、C01 和原版 S v1，支持原选旁路与 C 选轨后交给原生 MPC。使用 [共同截止与分阶段复现说明](online_c02/REPRODUCE.md) 核对边界、原生评价和控制器证据。入口限定本地开发场景。

## DE04 · S v2

[统一风险和父轨迹筛选](score_v2/scoring.py) 采用独立版本。[运行与独立验收](../step_E/score_de04/README.md)说明分组、场景、输入隔离和逐帧证据。保留上述 v1 复现入口。

## DE05 · 统一道路缓冲判据

[评分](score_de05/scoring.py)按同一规划快照中完整车身的有符号道路净距计算事件。Safety Margin 仍读取原栅格，障碍物仍用原掩码。旧 S v2 复现入口保留。 运行入口见 [DE05](../step_E/score_de05/README.md)。
