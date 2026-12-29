# DE05 统一道路缓冲判据

仅限家庭机器的三场景开发回归。沿用 DE04 S v2 的全套参数和原生服务。车辆当前标定、静态道路边界代理和同层支持检查不变。在有效位置，完整车身有符号净距不大于 0.5 m 记为道路缓冲触碰。等于阈值的侵入深度为零，触碰时长仍计入。原始栅格继续用于 Q 与诊断。此事件和原生越界、实际接触分别报告。

## 源码与构建

* `build.py` 只从已封存的 DE04 host、bundleD、bundleE 清单取文件，对照 SHA-256 后部署 `step_C/score_de05/scoring.py`、`step_D/online_de05/protocol.py`、`runtime/` 及主机专用 `control/`。构建失败要保留失败目录并另建空目录。容器不挂载历史固定样本或离线验收程序。
* D 树用于 B/D，E 树用于 C/E。`DE03_MODE` 和 `DE04_GROUP` 是原服务接口。会话版本为 `S_v2_DE05`。`solve_de05` 是重编译的内核符号，加载时检查。空间库每进程在独立临时目录重新编译。
* `historical.py` 独立恢复 DE03 的 D-S2 故障决策及两个全不可行节点。`fixed.py` 逐项关联 DE04 原行，调用实际道路风险与总分函数，无重新搜索。`test_de05.py` 在相同站位运行前后两版空间层与 C++ 内核。`legacy_wire.py` 读回历史下发并注入错误。
* `readback.py`、`independent.py`、`verify.py` 和 `step_B/online_de05/audit.py` 核验当前证据。旧 DE04 仍由旧入口按栅格解释。`gates.py` 负责 S5 后的完整性与安全复核。`report.py`、`actor_s4.py`、`s5.py` 只处理封存数据。

## 原机运行

脚本从仓库根定位现有项目，要求原生工程既有 Python 环境、离线 Docker 镜像、模型与地图缓存，以及 A01R、B02、C02、DE03、DE04 原始批次。显式设置 `N`、`BASE`、`U`、`HF_HOME`、`ZIP`。`BASE` 指向历史各批次的公共父目录。回传包 README 保存本机实际命令。

```bash
de05=step_E/score_de05/run.sh
"$de05" new
# 导出 new 打印的 P 和 T，再按顺序执行
export P T
"$de05" s5
"$de05" review
"$de05" remaining
"$de05" score
"$de05" export
"$de05" report
"$de05" pack
```

也可在两条独立终端中提前运行 `score --watch` 及 `export --watch`。这种模式下等前四场导出完成后用 `review` 做 S5 检查。review 自动复用已完成且封条相符的输出。单卡串行，每场有独立目录和种子证据。启动器只恢复缺失场次或已封存的待验收场次。任何驾驶失败须保留原记录，禁止通过换种子或重跑改善结果。

所有表格中命中的单位为帧，首触时刻为 1–64，0 表示未触碰。`trace_index.csv` 的行号与 `traces.npz` 第零维对应。无效位置查 `rm/om`，无效轨迹不参加排序。末诊断节点仅含六条 SDK 候选。表格中的 OUT 为同一行的引用，统计轨迹时不可再叠加一次。
