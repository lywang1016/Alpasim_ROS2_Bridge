# DE04 · S v2 原生小批

本入口保留 [DE03](../online_de03/README.md) 的时钟、车辆标定、S v1 的进度基准、动力学、R2.7 搜索配置、原生 MPC 与评价 U。只在独立目录构建 S v2。候选和完整优化方案统一用栅格净距不超过 0.5 m 判定触碰，再从同一批实例框和路缘求有符号净距。每类风险对首触、触碰时长、最大及累计归一化侵入等权。公式见任务包 METHOD.md。0.25 m 栅格与 64 个未来时刻固定，起点只用于检查当前道路接触。

[评分](../../step_C/score_v2/scoring.py) 按 F、S、Q、是否 Edge 原选、负索引降序排序。[分组](../../step_D/online_de04/protocol.py) 使 B/D 只读取已提交的当前和历史，C/E 读取记录的非自车未来。所有组仅在非末节点下发。B/C 经[纯选入口](../../step_B/online_de04/pure.py)发送原消息。D/E 只处理一条父计划，原有道路开关或六条全部未通过 F 时调用 STOMP，之后进入 S–T。仅在无法形成合法几何时允许阻断调速。全不可行的 P 只能作修复起点。若无合格方案，停止并保留证据。

## 在原环境复现

使用原生工程的 Python、已缓存的容器、Edge 快照与场景。要求 DE03 完整 analysis 归档和 A01R、B02、C01、C02 等原始会话。按本机实际目录预设 N、BASE、U、HF_HOME、ZIP，分别指向原生仓库、实验归档根、USDZ 根、模型缓存和 DE04 任务包。原始数据不进入 Git。每次 new 都会创建新批次并打印 P 和 T。后续命令需要导出这两个变量。

```bash
bash step_E/score_de04/run.sh new
# 使用 new 输出的 P 和 T
export P T
bash step_E/score_de04/run.sh batch --until D-S2
bash step_E/score_de04/run.sh batch
bash step_E/score_de04/run.sh score
bash step_E/score_de04/run.sh export
bash step_E/score_de04/run.sh pack
```

score 与 export 可分别用 --watch 跟随已封存、通过独立验收的会话。遇到技术异常需保留该次原始日志和原因后再决定能否同种子补跑。驾驶失败与无有效输出不重试。禁止使用正式测试集替代开发场景。

## 运行目录和核验

- [build.py](build.py) 核对两套 DE03 部署清单、13 个文件的前置摘要以及任务包的未改动部分。在线入口和搜索器增加纯选择分支、证据输出，评分、几何、优化参数保持随包版本。重新编译 span 与 solve_v2，运行镜像内实测导入。原生服务使用独立只读扩展。保留旧的 DE03_MODE 作为世界来源标识，DE04_GROUP 唯一标识真实方法。
- [adapt.py](adapt.py) 在独立主机树中接入 [readback.py](readback.py) 与 [independent.py](independent.py)，对照原生请求、SDK、真实 MPC 入口和后继姿态。自动生成的主机源码随回传包提供。Python 与 C++ 对六候选逐帧交叉查询。服务器端规划没有访问评测结果或回传目录。
- [history.py](history.py) 只读取历史归档。固定 P/T 对及六选一重排与四个固定节点的重新搜索分别保存。线上不锁定固定节点索引。
- [export_runs.py](export_runs.py) 按会话保留每条进入完整查询的 64 帧轨迹净距和掩码。trace_index.csv 的 row 对应 traces.npz 的第一维，SDK 行的 selected 表示父计划，搜索行的 selected 表示分支胜出，delivered 表示最终下发。未知位置以 om/rm 为准，不参与打分。未延伸满时域的束搜索内部状态仅见原始 tree 文件。

