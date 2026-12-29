# B02 · 恒速度外推未来 BEV 的在线六选一

本目录将 [B01](../cv_b01/README.md) 的选择器接到独立的原生 AlpaSim 运行副本。适用范围是本机 A01R 的五个开发场景、固定回放交通和 100 ms 时钟。它使用同一份当前自车与历史实例观测，预测 64 个未来点，再交由原网格、原 S v1 和原生 MPC。代码不向原生 checkout 打补丁。

## 入口与顺序

- [复现步骤](REPRODUCE.md) 区分包内自检、只读历史回放和新会话。先运行 `preflight.sh`，由 `batch.py` 逐场启动和验收。仅接受 shadow-S2、B-S2、B-S4、B-S5、B-S1c、B-S3 的连续子序列。首场接管不得复用旁路的状态。
- `binding.py` 负责当前非自车实例、时钟和静态地图，`session.py` 负责观测顺序和末步意图，`live.py` 将意图绑定到原生载荷。`bundle.py` 只构建驾驶所需的最小导入树，`launch.py` 在一次性副本中插入钩子。保留 SDK 原序、原选和上一原选缓存。
- `history.py` 以受限前缀逐步核对 B01。`readback.py` 和 `validate.py` 在退出封存后重建 ASL、SDK、控制请求与实际 MPC 参考，才允许下一场启动。`cache_check.py` 核对上一计划的真实缓存与原生选轨函数。`mask_audit.py` 专用于局部道路几何未知导致的技术退出。保留现场，不能通过强制掩码有效、删候选、缩短时域或切回原选来通过检查。
- `post.py` 调用 C02 的共同窗原生评价、实际接触及无缓冲几何。`exposure.py` 复用 A 的 TTC、事件、运动与各时域误差。`assemble.py`、`risks.py`、`attempts.py`、`review.py`、`road_detail.py`、`figures.py` 汇总已封存结果。`evidence.py` 和 `pack.py` 保存可复核材料。`verify_return.py` 只用标准库核对返回包。
- 详见[源码定位](source_trace.md)和[表格说明](TABLES.md)。数据盘下的新结果目录与仓库分离。模型、场景、ASL、逐帧 NPZ 和容器完整日志只保存在本机。

本目录没有 D/E 优化、训练、正式场景队列或填表入口。任何新场景、交互交通、未知地图、不同标定或时钟都需要单独核实适用条件。
