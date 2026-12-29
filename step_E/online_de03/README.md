# DE03 · 五场原生小批

## 输入与运行

使用 Bridge 根目录、已安装的官方 Python 3.12 环境及本机缓存。依赖现有 A01R、C01、B02、C02、E02 实验目录和下载的 DE03 任务包。路径默认值和离线环境变量在 [run.sh](run.sh) 中。要求已有匹配的 Docker 镜像、独占 NVIDIA GPU、g++、Compose、zstd、Edge 权重和五个场景。训练数据、历史 SDK、历史计划与回传目录不挂载进规划容器。仅官方仿真器按原配置访问本场 USDZ。D 读取模拟器已提交的当前交通消息，E 通过只读记录轨迹接口访问非自车交通。

```bash
bash step_E/online_de03/run.sh new
```

该命令执行摘要、单元、真实内核、历史回归及容器探针，然后依次运行 E-S2、E-S4、E-S5、E-S1c、E-S3 与同序 D 场。打印的 `P` 是保留在数据盘的批次目录，`D` 是本机暂存目录。若要只运行首场，把 `--until E-S2` 传给 new。每场退出后先封存，再用新的进程复核。算法无解会终止本场发控并保留失败记录，无补发和补分。驾驶表现不影响后续启动。

```bash
export P=/path/to/DE03_batch D=/path/to/scratch
bash step_E/online_de03/run.sh resume
bash step_E/online_de03/run.sh post
bash step_E/online_de03/run.sh package
```

resume 仅在前一批进程已退出时使用。已封存但没有通过复核的会话只读回已有结果。确认为技术故障且没有 finished.json 的会话可用 `resume --retry E-S4` 保留旧目录并新建尝试。可在批次目录放置 PAUSE 阻止后续启动，运行期间放置会触发原生启动器的中止保护。`audit E-S2 D-S2` 可在保留本机暂存目录时独立重建指定会话的派生表，不运行仿真。post 使用已通过的会话生成独立指标，package 生成并在新目录解压检查结果。只读验包可在包根目录运行 `python3 -B verify.py`。

## 数据流

- [bundle.py](bundle.py) 以 B02 的最小运行包为基础。冻结算法按任务书摘要导出，R2.7 仅提取原 rebuild 函数以隔离离线读取。D 的 world 模块剥离 Actor 和 RecordedWorld。运行时只加载一种 step_C 模块名。容器实测记录 span.so、e02.so 和首次加载的 layers.so 路径。
- [launch.py](launch.py) 创建只读副本。原生驾驶返回、调度时钟、暖机、平滑、原生模型缓存、物理服务和 MPC 算法保持不变。[live.py](live.py) 在原生估计帧修正之前核验六个消息，读取当前状态、建立单次快照并接管输出。末节点保留六选一，禁止多发一次控制。MPC 包装层在求解前复制真实 ControllerInput，返回后落盘。
- [conditional.py](conditional.py) 根据父计划未来道路规划层、当前完整车身连续净距和稠密检查决定是否调用 [r27.py](r27.py)。一次调用对应 T 分支，未调用对应 ZT。每个控制节点只对同一父计划执行一次完整调速。车身中心仅用于几何。新输出按 64 个后轴点补起始时刻，转换到原生估计帧。[reference.py](reference.py) 校验时钟、旋转和摘要。保留 P 时直接使用原消息。
- [validate.py](validate.py)、[proof.py](proof.py)、[recheck.py](recheck.py) 校验原始文件、控制器、ASL、SDK 和历史输入，独立复算决策及增强搜索，并逐次检查控制返回到物理请求、物理响应到实车框和下一次后轴。D 的封存后评价另行对照记录交通。首帧、中间和末帧做截断前缀检查。
- [delivery.py](delivery.py) 重建原生两次坐标转换、时间插值和控制器输入，另外构造若下发 P 时的载荷。逐字节对照作为补充，验收阈值仍为三对 65 点时间全相同、位置误差小于 1 毫米和角误差小于 1 毫弧度。
- [outcome.py](outcome.py) 复用官方评价、统一 U 和原生接触区间统计。计分终点与实际观测窗分别列出。[diagnostics.py](diagnostics.py) 只在封存后复核实际完整车身净距、道路接触、未加缓冲重叠与原生候选几何。计划窗口数量不代表真实事故数。

## 本地证据

`runs/<label>/run-*/` 保存 live、trace、native、overlay、extension、setup 和基于文件的 sealed.json。`reviews/<label>/` 中的 gate.json 含实际会话、独立复核和任务书表格核验结果。所有测量时钟使用模拟时间微秒或明确记录的单调墙钟纳秒。报告用毫秒表示耗时。未经封存核验的记录不能作为完跑分数。

### 早停与验包

若 D 的零偏移分支在路径拟合时由冻结代码抛出 `Rejected: reverse segment`，外层批处理先保存原始目录的逐文件清单，再按 `stop.py` 复核。要求原始 fault 输入和复算输入逐项一致、P 不合格、未走 STOMP、同一拒绝可重现、`final(P, None)` 无结果且没有额外 MPC 请求。任一条件不成立就停止自动分类。禁止对该类算法失败使用技术重试。`stop_seal.json` 位于 `reviews/<label>/<attempt>/`，在线文件只读。中止场次缺少原生汇总时，读取器仅定位现有 ASL。全程使用原定场景时钟，实际覆盖只用于判断可读回的数据区间。`stopped_events.py` 从已观测部分取出原生逐帧几何及事件，无归一化全窗分数。

完整验收沿用任务包 `audit/check_pilot.py`。十场任一场早停时完整验收失败，输出保存在 `audit_results`。独立脚本 `verify.py` 对已完成场次单独按原版验收，对早停场次检查证据截止位置、无输出与控制前缀，并仅核对共同终点的配对。包内的证据通过与完整十场通过分别报告。

打包时将重读所需的任务文件、内核、日志和派生数据存至 `$P/analysis`。若原临时目录已过期，在仓库根目录设置 `P`，取消原先的 `D` 环境变量后运行 `bash step_E/online_de03/run.sh audit D-S2`。该命令仅读取原始数据并重建该场的派生证据，耗时与当前机器有关。

### 排名前出现未知掩码

D 会话若在六选一阶段由冻结选择器报告未知几何，保留现场，单独检验全体 384 个查询点。对本次首个 D-S3 执行 `python -B -m step_E.online_de03.stop_seal "$job"`、`python -B -m step_E.online_de03.map_retry "$job"`、`python -B -m step_E.online_de03.technical "$job"`。先核对同一场景与原始摘要，再以 `resume --retry D-S3` 只做一次独立技术重试。原始掩码、采样与统一时钟保持不变。未计分尝试的 99 次发控和最后一次没有排名的 SDK 输入单列在 attempts。重试无法保证未知覆盖消失。

当宿主监视器中断而 Compose 仍在运行时，`reattach.py` 可只对该批次现有作业继续采样。`close_existing.py` 要求原 runtime 自然返回 0、所有容器未重启、原作业目录绑定一致，随后仅对该项目关闭其余服务并调用原生取证。原始监测数据和恢复段分别存储，时间缺口不做插值。
