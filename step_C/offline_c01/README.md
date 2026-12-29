# C01 · A01R 固定计划离线重排

只处理 A01R_20261225_1025。每个完整时窗保留 SDK 原序六条，按原版 S v1 排序一次。缺录制交通时给出掩码和独立动力学结果。程序没有启动仿真、下载场景、推理和轨迹修复入口。

[运行与数据字典](REPRODUCE.md) 说明整个流程。执行 `bash run.sh` 需要外置原始批次、解压的 C01 任务包、BEV01 历史回传包、既有两仓和未使用的输出路径。只复算已交付的数值时，在回传包解压根运行 `python3 -B code/step_C/offline_c01/verify_return.py .` 即可。

| 文件 | 职责 |
|---|---|
| common.py、prepare.py | 目录、常量、身份验证、状态和共同导航、非自车交通、标定及地图 |
| grid.py、span.cpp | 同高度共享稀疏栅格、净距、有效域、上限与代理诊断 |
| compute.py、guard.py | 试点、原序六选一、序列化和封存校验 |
| Trajectory_Score_v1/、helpers/replay.py | 任务包同名文件，字节不变。由 compute 传入外置索引 |
| geometry_check.py、dynamics_check.py | 封存后独立重读矢量、重构约束和分数 |
| crosscheck.py、test_c01.py | 直接落格、遮蔽复算、置换与合成测试 |
| tables.py、review.py、figures.py | 分层、逐帧记录、局部相对运动和案例 |
| run.sh、bundle.py、verify_return.py | 全流程运行、对比两次测量并打包、解压只读核验 |

本地日志和交付件放仓库外。`span.cpp` 来自任务包 `reference/BEV01/reproduce/span.cpp`，只复用行跨度计算。新搜索域与未知判据见 `grid.py`。完整摘要随回传中的 `provenance.json` 保存。当前只对本批次空行驶面的道路线代理作了验证。更换车辆标定、地图来源或导航生成方式前需复核假设。闭环限制见 [开发建议](DEVELOPMENT_UPDATE.md)。
