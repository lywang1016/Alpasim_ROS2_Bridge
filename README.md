# AlpaSim ROS 2 Bridge

## AE01 学校部署与 A–E 闭环

发布接口为 AE01.1。B–E 使用 **DE07 规划进度**，D/E 保留 **DE06 统一终选**。研究代码在本仓库，运行时使用独立的官方 AlpaSim。学校 Blackwell 6000 是正式运行目标。A–E 不需要 ROS 2。初始化默认只做准备和检查。带组名的正式命令会启动真实仿真。

| 组 | 每场从本组实际状态重新生成六条候选 | 正式交付 |
|---|---|---|
| [A](step_A/README.md) | 原生 Alpamayo2-Edge、CLOSEST_LATERAL、原生 MPC | A_441_Return.zip |
| [B](step_B/README.md) | 当前与历史 21 帧恒速度外推，DE05 S v2 六选一 | B_441_Return.zip |
| [C](step_C/README.md) | 记录非自车未来，DE05 S v2 六选一 | C_441_Return.zip |
| [D](step_D/README.md) | 本场 21 帧恒速度外推，六选一，按需 STOMP R2.7、S–T E02.2 调速，DE06 统一终选 | D_441_Return.zip |
| [E](step_E/README.md) | 本场记录非自车未来，六选一，按需 STOMP R2.7、S–T E02.2 调速，DE06 统一终选 | E_441_Return.zip |

### DE07 如何计算规划进度

B–E 在筛选前按 SDK 原顺序计算六条候选的车身中心 XY 弧长，含当前点到首个未来点的共 64 段。用六条弧长的中位数冻结本次决策的基准。D/E 的优化、停车和制动方案都用 6.4 秒内实际走过的长度复评，沿用同一基准。规划进度不依赖导航投影。A、官方 U 和实际沿路线净进度的评价口径保持不变。

新包的 `run.json` 和逐步记录标记 `progress_version=xy_length_median_v1`。B–E 的方法指纹与旧版分开。公式、[部署和 CPU 验证](experiments/README.md#de07-规划进度)及旧版读回规则见运行说明。

### DE06 如何选择下发参考

1. D/E 各自按 F、S₂、Q 选出原始父轨迹 P。Q 中的进度项使用 DE07。保持六条的进度基准、P 的时间、位姿及索引不变。原有触发与搜索预算不变。
2. 将 P 与本次生成的全部完整可信方案放在同一环境下评分。按 F、S₂、Q 依次比较，完全同分保 P，其余同分保留最早生成者。优化没有可用结果时 P 仍参与。已知的 0.5 m 道路缓冲触碰、原始越界或障碍重叠参与评分并单独记录。未知支撑不能作为净空。
3. 仅当普通池含 P 全部 F=0，才按实测初速、加速度、转向和路径长度尝试受约束减速。加入制动候选后仍全不可行时，标记 `all_F0`，向原生 MPC 下发排序最高的完整参考。此规则只限 AlpaSim 仿真，F=1 也不保证安全或求解成功。终点只诊断。

核验方法、旧版兼容与取包见[运行和复核](experiments/README.md)。可用 `git rev-parse HEAD` 对照验收版本。两版开发小样只验证链路，不能作为正式成绩。

### 首次准备

需要 Linux x86_64，Python 3.11+、Git 与 Git LFS、uv、GNU patch、g++ C++17、Rust/Cargo、iproute2、findmnt、Docker Engine 和 Compose 插件、NVIDIA 驱动及 Container Toolkit。普通用户需要仓库 SSH 读权、本机 Docker 权限、NAS 读写及可互斥的 flock、足额空间与配额，有权下载 NVIDIA 模型、两个版本的 NuRec 数据和镜像。使用一张空闲且支持原生 BF16 的 GPU，清除 CUDA_VISIBLE_DEVICES。正式跑之前按本机两版小样用量及资产预留空间，持续监控，不精简 ASL、候选、观测或控制证据。多主机不共跑一个输出目录。

在新机器按需先登录。模型和资产使用 Hugging Face 账户已获授权的 `nvidia/Alpamayo2-Edge`、`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`。通过交互式凭据管理工具登录，HF_HOME 与下面的机器配置保持一致。已有登录可复用。缺权限先联系管理员开通，不将密钥写入命令行、仓库或日志。

```bash
unset CUDA_VISIBLE_DEVICES
git lfs install --skip-repo
hf auth login
docker login nvcr.io
nvidia-smi
docker compose version
findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS
```

基础镜像是本地锁定的 `alpasim-base:0.212.0`，需要在已授权的机器间分发。渲染器可一起导入，缺失时初始化按摘要拉取。先由原机管理员在可信源核对镜像 ID，再通过授权通道传输 tar 和独立校验值。

```bash
docker image inspect -f '{{.Id}}' alpasim-base:0.212.0 nvcr.io/nvidia/nre/nurec-ga:26.10.00
docker image save -o AE01-images.tar alpasim-base:0.212.0 nvcr.io/nvidia/nre/nurec-ga:26.10.00
sha256sum AE01-images.tar > AE01-images.tar.sha256
```

在学校镜像文件所在目录执行下列命令。已有正确镜像时可跳过。若本地同名标签已指向其他镜像，先由管理员隔离，避免替换正在使用的版本。

```bash
sha256sum -c AE01-images.tar.sha256 && docker image load -i AE01-images.tar
docker image inspect -f '{{.Id}}' alpasim-base:0.212.0 nvcr.io/nvidia/nre/nurec-ga:26.10.00
```

基础与渲染镜像 ID 依次为 `sha256:317cf56ee05864efa728632ee47efd71d1d32264363326405b6f19e5006d3a5b`、`sha256:cec2374b07e7f48d08cb7dafd7ec296a0b3dafabc46aa8e96b1564842021776d`。清单和源锁见 [release.lock.json](experiments/release.lock.json)、[freeze.json](experiments/contract/freeze.json)。镜像不随 Git 分发。

在学校项目父目录运行。第一次提示填写绝对路径，使用不含空格和符号链接的独立目录。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch main --single-branch git@github.com:lywang1016/Alpasim_ROS2_Bridge.git
cd Alpasim_ROS2_Bridge
bash experiments/setup_school.sh
```

- 初次设置保存到 Git 忽略的 `experiments/machine.local.toml`。指定真正挂载点、NAS 下两个互不嵌套的目录 `archive` 和 `usdz`、Bridge 外的官方仓和 HF_HOME、单个 GPU 序号或 UUID。官方仓位置填不存在的新目录或锁定版本的干净仓库。挂载源需与 `findmnt -n -T "$MOUNT" -o SOURCE` 一致。配额 `user` 使用 Linux quota，只有管理员已确认文件系统向本账号返回有效可用额度时才可选 `statvfs`。`min_free_gib` 是逐次检查的下限，不能代替全程容量预算。
- 非交互初始化可预置 [machine.example.toml](experiments/machine.example.toml) 各字段，对已有配置直接复用。首次可用 `cp -n experiments/machine.example.toml experiments/machine.local.toml` 并填写，也可运行 `bash experiments/setup_school.sh --config "$CONFIG"` 使用外部 TOML。若一直使用外部配置，组命令也加 `--config "$CONFIG"`。
- 初始化核对或创建官方 `https://github.com/NVlabs/alpasim.git` 的 `0fceec9ebc917a7f910811b677739ddebbabba51` 版本、V5 导航 256 片、车头贴图、Python 3.12.14 锁定环境和 SDK `02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e`。Edge 快照 `b92b6aa326bd3e2235db28f248ad5a30b5890e64`。按实际二进制、权重和 CPU 参数、容器 GPU、BF16、注意力、C++ 动态库、挂载及读写锁验证。完整驾驶与渲染扩展需下面的真实开发小样验收。驱动或扩展不兼容时在学校按锁修复环境，禁止自动换模型、镜像或推理精度。
- NAS 缓存以资产 UUID 命名，两版均按固定数据提交核验 LFS 大小和 SHA-256、USDZ 结构和场景身份。首次使用无证明的已有文件需要访问元数据。仅缺文件时下载到同卷暂存目录，逐资产加锁，验完原子发布。正式启动前不会批量抓取 441 个 USDZ。缺资源先恢复挂载、权限、认证、锁定镜像或正确的官方检出，再执行同一初始化。损坏的证据需隔离核查。

### 拉取、精确复现与到机自检

已有仓库先确认工作区干净，`origin` 指向本人仓库。仅快进本地 main。初次到机或缺少资源时执行 `bash experiments/setup_school.sh`。已完成初始化且配置未变时可用 `--check` 核验。

```bash
git status --short --branch
git remote get-url origin
GIT_LFS_SKIP_SMUDGE=1 git switch main
GIT_LFS_SKIP_SMUDGE=1 git pull --ff-only origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
unset CUDA_VISIBLE_DEVICES
bash experiments/setup_school.sh --check
```

正式开跑前记录 `git rev-parse HEAD` 的完整 40 位 SHA。五组使用同一提交，中途不要更新。未来 main 前进后，需要精确复现时，可用发布时记录的 SHA 另建工作树并复用机器配置。

```bash
read -r -p "发布提交的完整 SHA " RELEASE_SHA
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "../AE01-$RELEASE_SHA" "$RELEASE_SHA"
cp -n experiments/machine.local.toml "../AE01-$RELEASE_SHA/experiments/"
cd "../AE01-$RELEASE_SHA"
test "$(git rev-parse HEAD)" = "$RELEASE_SHA"
bash experiments/setup_school.sh --check
```

无副作用的 dry-run 仅需入口 Python 和 Git，直接从调度器生成各组计划。学校首次到机建议运行双版本真实小样检查渲染与执行。`--check` 使用已有环境和两版缓存，`--smoke` 选择 [smoke_dev.csv](step_A/manifests/smoke_dev.csv) 两条独立开发样本，给每组建立独立 SMOKE 目录，完成评价、复核与打包。需要补齐依赖或缓存时先运行普通初始化。可仅用 `bash experiments/run_full.sh E --smoke` 验证指定组。

```bash
plans=$(mktemp -d)
for group in A B C D E; do bash experiments/run_full.sh "$group" --dry-run > "$plans/$group.csv"; done
python3 -B experiments/verify_release.py --plans "$plans"
```

以下可选命令会启动真实开发场景，仅在允许闭环验证时使用。

```bash
bash experiments/setup_school.sh --check --smoke
```

五组开发自检会在单组返回 PARTIAL 后继续检查其余组，最后列出未完整的组并返回退出码 2。启动器报错或收到中断时先修复现场，再用原命令恢复。正式组始终独立运行。

### 正式单组运行与取包

准备好后在仓库根目录任选一行。每行独立运行一个组的 441 场，可先运行 E。各场从该组实时会话启动，训练、开发样本、875 场复验及其他组结果均不进入本组调度。A–E 采用同一 [441 场清单](step_A/manifests/pai_curated_val_441.csv)，26.01 有 177 场，26.04 有 264 场，同时保留 validation 220 场与 test 221 场。

```bash
bash experiments/run_full.sh A
bash experiments/run_full.sh B
bash experiments/run_full.sh C
bash experiments/run_full.sh D
bash experiments/run_full.sh E
```

历史 DE05 的 `NO_VALID_OUTPUT` 仍按当时规则回读。通过前缀核验后计入 N/O 和提前结束 R，缺少共同终点时该场 U 和整组 X 留空，保留 PARTIAL。DE06 有完整可评分 P 且输入、进程和通信正常时，每个非终端决策发一条参考。输入损坏、错位、进程或通信故障须保留技术错误，不能用上一帧参考代替。

每次运行先锁定 SHA、方法、协议、环境、场次、起点规则与重复号 1。一次只运行一组、一场和一张卡。终端显示进度、问题记录、最终状态、绝对路径和 SHA-256。每组完整包在 `<archive>/FORMAL/<Bridge完整SHA>/<组>/<组>_441_Return.zip`。例如取回 A 后，`PACKAGE` 指向 ZIP 绝对路径，旁边保留同名 `.sha256` 校验文件。

```bash
(cd "$(dirname "$PACKAGE")" && sha256sum -c "$(basename "$PACKAGE").sha256")
python3 -B experiments/check_package.py "$PACKAGE"
python3 -B experiments/verify_release.py --package "$PACKAGE"
```

- **恢复**　同一版本和机器配置下重输原命令。核对每次尝试、原始日志封存、绑定的命令和指纹后复用已完成场次。缺少归档包可以从已验证的证据重建。已签收内容不一致即停止，保留旧包。NAS 掉挂时只在恢复原挂载、确认来源和可写额度后继续。遇到协议、软件、占用或文件冲突先查本组 `identity.json`、`dispatch.json`、`checks/`、`receipts/` 和 `scenes/<key>/try-*/`。禁止通过删除凭据、重置索引或切换组别续跑。
- **失败**　无驾驶证据的技术失败每键最多两次尝试。出现驾驶证据、无有效输出、求解异常、沿用、碰撞、越界和真实低分均留存，禁止换结果。证据缺失或中断用非零退出和 PARTIAL 包或中断记录标明，数据卷不可用时以终端错误及已落盘的尝试为准。`analysis/` 保留逐场重算和验证记录。大文件完整留在 NAS，取回脱敏结果 ZIP 与校验值。
- **统一协议**　每步 22 张图像、6 相机、BF16、10 Hz、2.2 秒预热、原序 6 条候选和 64 个未来点，含当前点的 MPC 参考为 65 点。交通与导航用 RECORDED。B/D 只读当前和过去两秒，C/E 使用完整记录非自车未来。规划道路事件用整车几何净距 ≤ 0.5 m，相等时触碰而深度为零。首轮按 F、S₂、Q、Edge 原选、负索引降序。D/E 道路条件或六条全不可行触发 STOMP，按 DE06 比较 P 和完整优化时序，允许提前停车或只走完部分路径。
- **评价**　先核对原始连续时钟。Δ 为 100000 µs，末状态 `t* = t₀ + Δ floor((min(t_plan,T_src − 6400000) − t₀) / Δ)`，末发控在前一拍。末节点诊断 RPC 与发控分别计数。X 为共同截止原生 rollouts 分数的场景均值。计分提前结束后全程无缓冲安全事件仍计入 AL–AO。逐场重算 GT 进度和控制参考，分列参考送达、求解失败和沿用命令。列号、缺测原因、分母见包内 field_audit.json。V、EY 待人工确认。DC–DF 已退出报告，兼容字段固定为 null，HB、HC 不输出。各阶段耗时有嵌套，不能相加成总耗时。
- **边界**　[共用入口](experiments/README.md) 是本次发布链路。旧 `step_A/run.py` 的 P1 分阶段计划与 HOME_REFERENCE_ONLY 锁、`step_E/score_de05/run.sh` 的旧任务依赖与 `step_D/online_de05/protocol.py` 的开发序列保留作复核。正式链路只复用其组别映射，使用版本化代码生成原生覆盖文件，官方检出不打补丁。研究目录下各组的旧命令属于开发历史。

## ROS 2 Bridge

在同一个仓库中运行 AlpaSim、ROS 2 bridge 和 NVIDIA Alpamayo 2 Edge。AlpaSim 提供六路相机和仿真状态，ROS planner 用相机、历史自车位姿和导航文本生成轨迹，外部 driver 把选中的轨迹交给仿真控制器。RViz2 用于查看相机、地图、车辆和轨迹。

## 新机器首次运行

需要 Ubuntu 24.04、系统 Python 3.12、ROS 2 Jazzy（含 RViz2、`robot_state_publisher`、`colcon`）、`uv`、Rust/Cargo、Git LFS，以及能访问 NVIDIA GPU 的 Docker Compose 环境。首次运行需要联网。Hugging Face 账号需要 [Alpamayo 2 Edge 权重](https://huggingface.co/nvidia/Alpamayo2-Edge) 和 [NuRec 场景](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) 的访问权限。

从这个仓库的 Git 地址克隆代码，进入仓库根目录。已有 checkout 时先 `git pull --ff-only`。下文命令均从仓库根目录执行。

```bash
nvidia-smi
docker compose version
uv --version

/usr/bin/python3.12 -Es ros2_ws/scripts/setup_edge_host.py --build --login \
  && bash ros2_ws/scripts/ros_sim smoke
```

`--login` 会提示输入 Hugging Face read token。已设置 `HF_TOKEN` 或当前机器已登录 Hugging Face 时，可以省略这个参数。脚本用此 checkout 的 `.proto` 生成绑定，并用 `/usr/bin/python3.12` 构建 Jazzy 消息和节点。即使终端激活了 Conda，ROS 构建也使用同一个系统解释器。

Edge 优先复用官方 Hugging Face 缓存里完整的 snapshot。升级时从旧 ROS 工作空间移到 `.local/ros-models/` 的已有官方权重也可以直接加载。若用 `hf download --local-dir` 下载到了单独的目录，首次命令可加 `--checkpoint /实际路径`。脚本记录该目录，`planner` 和 `smoke` 会直接从它加载。`GPU_FORWARD_OK` 表示模型已完成一次 GPU 推理。

## Edge 模型闭环和 GT 真实轨迹回放

在同一台主机、同一 checkout 和同一 ROS 域中运行。新机器按上面的步骤准备一次。已有环境升级后，关闭旧程序，再用 `bash ros2_ws/scripts/ros_sim check` 检查两种 planner 的切换、ROS 消息和 V5 导航。此检查不启动 GPU 模型或 Docker。

从仓库根目录分别打开四个终端。只在终端 2 选择控制策略。

| 终端 | 命令 |
| --- | --- |
| 1 · RViz | `bash ros2_ws/scripts/ros_sim rviz` |
| 2 · planner，二选一 | `bash ros2_ws/scripts/ros_sim planner edge` 或 `bash ros2_ws/scripts/ros_sim planner gt` |
| 3 · driver | `bash ros2_ws/scripts/ros_sim driver` |
| 4 · 仿真 | `bash ros2_ws/scripts/ros_sim sim` |

等到终端 2 显示 `EDGE_READY` 或 `GT_READY`，终端 3 显示 `ROS_STEP_READY planner=auto` 后再执行终端 4。默认场景是 `clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716`，默认运行 200 步。场景结束时可能提前截止。预热期间由录制轨迹驱动。接管后每步等待当前规划结果，推理耗费几秒也只推进 0.1 秒。

**切换 planner** 时先等终端 4 正常结束。保留 RViz 和 driver，在终端 2 用 Ctrl+C 停止原 planner，启动另一条 planner 命令。等它就绪后，在终端 4 再次执行相同的 `sim` 命令。若上次仿真被强制中断且 driver 报旧会话未关闭，请重启 driver。旧的 `edge_ros` 和 `gt_ros` 入口继续可用。

### 两种输入怎样进入同一个 driver

- planner 进程在 `.local/` 持有与 ROS 域对应的文件锁。进程退出即释放。仿真启动时读取正在运行的 planner，driver 在每个会话开始时再次读取并固定本轮策略，runtime 连接的地址为 `host.docker.internal:6791`（容器访问宿主机的默认地址）。未找到活动 planner 时，`sim` 会直接退出。
- 两个预设都在预热结束、首个闭环控制步之前用最近的已执行位姿同步车速、横摆角速度和执行器状态，清除 MPC 求解器的旧初值。第一步立即跟踪 planner 输出，后续保留闭环动态。此行为由预设在容器内自动启用，不需要在 shell 配置环境变量。

- 两者使用 2.2 秒预热、六路相机、记录路线、10 Hz 控制、零规划延迟和非线性 MPC。相机按 `ros_step_6cam` 请求 1900 × 1080，渲染宽度随标定变化。老的 `surround_6cam` 继续供其他流程使用。
- Edge 从 ROS 六路图像中取 22 帧，使用 20 个历史位姿和按时间匹配的 V5 导航文本。当前曝光必须和规划时刻对齐。历史只取目标时刻及之前最近的曝光，容差最多 100 ms。默认一次生成 6 条候选，第一步用首条，之后按 `CLOSEST_LATERAL` 和前一条计划比较。控制周期和 6.4 秒预测窗口相互独立。
- GT 模式下 runtime 把记录的未来位姿转换到当前真实车体坐标系，通过 `submit_recording_ground_truth` 传给公共 driver。`gt_step_planner.py` 在同一请求内读取并重采样。默认 64 点，片尾只取还存在的整步，禁止向后外推。GT 只提供参考轨迹，实际运动经过同一个 MPC 和仿真动力学，允许有跟踪误差。要看原始记录请查看参考轨迹。
- Edge 模式关闭记录真值 RPC 并拒绝误送的真值。两个 planner 都向 `/alpasim/planning/ego/trajectory` 发布 `base_link` 系下从 0.1 秒开始的点。driver 校验生产者、请求号和时刻，补上当前点并变换到仿真坐标系。过期响应会被丢弃，默认 240 秒超时后报错。切勿同时启动两个 driver。旧采集脚本和旧 GT 节点保留。

### Docker 子网选择和回收

每轮 `sim` 结束后，启动器只尝试回收该轮已退出的 Compose 容器及其空闲 bridge 网络。正在运行、仍有连接或归属不清的项目会跳过。
Runtime 通过 Compose 的 `host-gateway` 映射访问 `host.docker.internal:6791`，无需固定某个仿真网桥的 IP。

`ros_sim sim` 在每次启动 GT 或 Edge 前读取本机 Docker 网络、IPv4 接口和所有路由表。它避开已占用的私网段和非默认路由，从剩余空间中选一个 `/24`（空间紧张时用 `/28`），写入本次 `docker-compose.yaml` 的 `microservices_network.ipam.config`。这可以绕过 Docker 自动地址池耗尽的问题，无需修改 Docker 守护进程配置。启动时检查 `ROS Compose subnet` 日志即可看到所用网段。

以下命令仅用于回收旧的仿真网络。先预览，需要时再执行第二行。`Eligible 0` 表示没有符合清理条件的项目。

```bash
bash ros2_ws/scripts/ros_sim cleanup
bash ros2_ws/scripts/ros_sim cleanup --apply
```

清理只匹配本地 `runs/edge-ros-*` 和 `runs/gt-ros-*` 下启动器创建的 Compose 项目。
清理会移除已退出容器的可写层及其 Docker 日志。镜像、卷和磁盘上的 `runs/` 文件（含 ASL、轨迹、报告）会保留。
无需停止主机的 RViz、planner、driver。
若提示 `No free private`，请检查 `ip -4 route show table all`、VPN 路由和 `docker network ls`。

### 更换场景和规划选项

选择提供六路相机和 V5 导航的场景。首次使用新场景时先在本仓库准备导航数据。`sim` 的参数顺序均为步数、场景 ID、可选 Hydra 覆盖项。

```bash
scene=clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716
/usr/bin/python3.12 -Es ros2_ws/scripts/setup_edge_host.py --scene "$scene"
bash ros2_ws/scripts/ros_sim sim 200 "$scene"
```

| 参数 | 用途 |
| --- | --- |
| `ros_sim planner edge --navigation-source official` | 默认使用本次 runtime 请求的 V5 文本 |
| `ros_sim planner edge --navigation-source geometry` | 用路径几何生成文字，仅供消融实验 |
| `ros_sim planner edge --candidates 1` | 单候选诊断，默认 6 |
| `ros_sim planner edge --seed 42` | 可复查的实验，逐步使用种子 42、43、44 等。默认与当前官方预设一样不强制确定性 |
| `ros_sim planner gt --ros-args -p use_sim_time:=true -p trajectory_horizon_s:=4.0` | 测试较短 GT 窗口，可在 0.1 至 6.4 秒内按 0.1 秒设置 |

### 右转、让行和执行误差的诊断

仿真结束后执行 `report`，默认读取最后修改的 Edge 或 GT 运行目录。可显式指定某次 Wizard 目录或单个 `rollout.asl`。查看历史碰撞时也可以直接重读旧 ASL。`--official` 接受相同场景的官方 ASL 或单次运行目录。报告仅执行离线诊断。

```bash
bash ros2_ws/scripts/ros_sim report
# 可选，指定已有的本地运行目录
bash ros2_ws/scripts/ros_sim report runs/edge-ros-XXXXXX
# 可选，对照已有的官方结果
bash ros2_ws/scripts/ros_sim report --official /path/to/one/official/rollout.asl
```

日志位于 `runs/ros-plans/<session>.jsonl`。报告在 `runs/ros-reports/`。控制台输出文件名。旧 ASL 缺少的候选、模型文字和选轨索引无法补齐。报告按会话和微秒时间戳关联，缺失测量标为 `null`，不能当作零误差。`selected_zero_based` 从 0 开始，终端的 `selected=1/6` 则对应索引 0。

| 诊断项 | 解读 |
| --- | --- |
| `last_warmup_step` | 预热最后一步的参考、控制器返回值和实际执行值。预热时控制器返回值可能被录制位姿覆盖。 |
| `first_step` | 第一次接管的 0.1 秒。`reference`、`ctrl_return`、`realized` 各为前移米数、左移米数、航向变化度数。`yaw_error_deg` 是参考与实际的航向差绝对值。`coerce_dynamic_state` 只表示请求同步动力学状态，新预设应在接管首步为 true。 |
| `footprints_2d.overlaps` | 接管后逐个采样时刻检查自车与其他参与者的有向矩形。按 ID 显示首次重叠相对秒数 `first_s` 和重叠帧数 `frames`。`{}` 表示有效配对中未发现重叠，`null` 表示没有可计算的配对。忽略高度和帧间运动，不能替代官方碰撞评分或责任判断。 |
| `first_decision_us`、`first_in_0m_us` | 第一次决策和导航第一次显示 0 米的时刻。导航距离会受自车位置影响，不能单独作为过线时间。 |
| `min_tick_speed_mps`、`below_0_2_mps_s` | 接管后车体原点相邻帧的平均移动速度最小值和低于 0.2 m/s 的累计时间。只统计可用 100 ms 区间。 |
| `realized_net_xy_yaw` | 首次规划到最后一次执行的实际位移与航向角变化，单位 m、m、度，右转为负。 |
| `candidates`、`driver` | 0.1、1、2、3、6.4 秒时的候选摘要和最后采用的路径。六个采样可能共享同一段推理文字。 |
| `residuals` | ROS 到 driver 取以上五个时刻，driver 到参考、参考到实际取下一控制步。`n` 表示有效对数，最大距离和航向误差分别统计。 |
| `nearby` | 附近参与者中心坐标，自车前方为 x 正方向，左方为 y 正方向。需要跨帧检查来车与自车的相对运动。 |
| `comparison` | 同场景两次运行的时差和接管前相同时间戳的相机编码字节对照。不同编码字节不一定意味着解码后像素不同。 |

一个场景的一轮采样只用于定位问题。对照时请保留相同的起点、场景版本和步数，记录 checkpoint、导航、控制器、采样种子及渲染版本。当前旧版分支的车辆引擎盖遮罩与新版官方预设存在差别。对照中不要用未来真值挑选 Edge 轨迹。

## RViz 配置与 ROS 接口

RViz 的 Fixed Frame 设为 `map`。六路 `sensor_msgs/msg/Image` 的默认话题如下。

| 相机 | 话题 |
| --- | --- |
| 左前侧视 | `/alpasim/camera/cross_left/image` |
| 前广角 | `/alpasim/camera/front_wide/image` |
| 前长焦 | `/alpasim/camera/front_tele/image` |
| 右前侧视 | `/alpasim/camera/cross_right/image` |
| 左后 | `/alpasim/camera/rear/image` |
| 右后 | `/alpasim/camera/rear_right/image` |

| 接口 | 用途 |
| --- | --- |
| `/clock`、`/tf`、`/tf_static` | 仿真时间和 `map`、`base_link`、传感器坐标变换 |
| `/alpasim/ego_state` | 当前自车状态 |
| `/alpasim/planning/step/session`、`/alpasim/planning/step/request`、`/alpasim/planning/step/response` | 公共会话、规划请求和错误响应 |
| `/alpasim/route/model_navigation_text` | 带时序信息的官方导航文本 |
| `/alpasim/route/map`、`/alpasim/route/model_input` | 地图路线及自车坐标系的 route 点 |
| `/alpasim/planning/ego/trajectory` | planner 给 driver 的未来轨迹 |
| `/alpasim/ego/executed_path` | 本轮实际执行路径 |
| `/alpasim/map/markers`、`/alpasim/actors/markers`、`/alpasim/navigation/markers` | RViz 地图、交通参与者与导航可视化 |
| `/alpasim/map/get_vector_map` | 请求缓存的矢量地图 |
| `/alpasim/navigation/get_ground_truth_ego_trajectory` | 使用记录轨迹的回放、数据采集与评估接口 |

用 `ros2 topic list` 和 `ros2 topic hz /alpasim/camera/rear_right/image` 检查是否有图像流。直接调用 `ros2` 命令前，在 Bash 中加载 `source /opt/ros/jazzy/setup.bash` 与 `source ros2_ws/install/setup.bash`。

### 保存六路相机布局

受 Git 管理的配置是 `ros2_ws/src/ego_vehicle_description/rviz/my_config.rviz`。`ros_sim rviz` 从 ROS 包的 `share/ego_vehicle_description/rviz/` 目录加载安装后的文件。调整布局后，用 RViz 的 **Save Config As** 保存到上述源码路径，再 `git add` 该文件。

对已构建过的工作空间，修改布局后可以只重装车辆描述包，再重启 RViz。

```bash
bash -c 'source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --base-paths src --packages-select ego_vehicle_description'
```

## 仓库结构与本地文件

| 路径 | 内容 |
| --- | --- |
| `src/wizard/`、`src/runtime/`、`src/grpc/` | AlpaSim 场景启动、仿真循环和 gRPC 协议 |
| `src/driver/` | Edge 与 GT 共用的外部 driver，以及其他独立驱动和配置 |
| `ros2_ws/src/alpasim_bridge/`、`ros2_ws/src/alpasim_msgs/` | ROS 数据桥接、消息和服务 |
| `ros2_ws/src/alpasim_planning/` | Edge planner、独立推理 worker、轨迹选择与回放 |
| `ros2_ws/src/ego_vehicle_description/` | URDF、RViz 布局与启动文件 |
| `ros2_ws/src/alpasim_dataset_tools/` | 数据采集与 clip 管理 |
| `ros2_ws/scripts/` | 主机准备、`ros_sim` 统一入口和录制脚本 |
| `auto_annotation/` | 离线标注入口、划分表、BEV、地图、灯态和标志识别、英文复核页面和测试 |
| `jepa_training/` | 独立的训练目录，当前预留 |

源码和六路 RViz 布局随 Git 同步。各 checkout 的大文件、构建产物和凭证由该机器生成。

| 本地位置 | 内容 |
| --- | --- |
| `.local/uv/`、`.local/alpasim-venv/` | 依赖缓存和此 checkout 的 AlpaSim Python 环境 |
| `ros2_ws/build/`、`ros2_ws/install/`、`ros2_ws/log/` | 本地 ROS 构建产物 |
| `.local/edge-sdk/`、`.local/edge-venv/` | 官方 Edge SDK 及独立推理环境 |
| `~/.cache/huggingface/hub/`（或设置的 `HF_HUB_CACHE`） | 官方 snapshot 和模型权重，供同一机器共享 |
| `.local/edge-checkpoint.txt` | 本 checkout 使用的权重路径 |
| `auto_annotation/.venv/`、`auto_annotation/models/` | 标注环境、Autoware 灯态模型和 YOLO11s 标志模型 |
| `src/runtime/edge_nav_data/v5_anonymized/` | 已下载的官方 V5 路线索引 |
| `data/nre-artifacts/` | NuRec 场景缓存 |
| `runs/edge-ros-*/`、`runs/gt-ros-*/` | Edge 闭环与 GT 回放的每轮仿真日志 |

## 回放与数据采集

GT 回放的四终端启动命令见上文。`alpasim_planning` 还提供 `synthetic_trajectory_planner` 用于控制调试。采集任务中的车辆轨迹可从 `/alpasim/ground_truth/ego/future_trajectory` 获取。

`alpasim_dataset_tools` 中的 `data_batch_recorder` 使用独立输出目录，通过 clip 活动信号分段保存。批量采集的场景范围、输出目录和候选清单由 `ros2_ws/scripts/` 里的采集脚本提供。同一条录制链路中的 recorder 和场景脚本使用同一个绝对输出目录。

## 常见问题

| 表现 | 检查方法 |
| --- | --- |
| 权重下载返回 401 或 403 | 确认账号已获模型和 NuRec 访问权限，使用 `setup_edge_host.py --build --login` 登录。显式设置的 `HF_TOKEN` 会优先使用。 |
| 系统 Python 缺 `catkin_pkg`、`rclpy` 或 `colcon_core` | 检查 Ubuntu 的 Jazzy 和 colcon 安装，使用 `/usr/bin/python3.12 -Es ros2_ws/scripts/setup_edge_host.py --build`。 |
| planner 一直停在 `EDGE_READY` | 查看 driver 是否监听 `6791`、Wizard 是否启动成功、Docker 内能否访问配置的宿主机地址。默认 driver 地址为 `host.docker.internal:6791`。 |
| 提示缺图像帧 | 确认场景实际提供六路相机，检查图像时间戳、桥接吞吐量和 `ros_step_6cam` 预设。 |
| GT 回放报 `submit_navigation` 未实现 | 关闭旧的普通外部 driver，使用 `bash ros2_ws/scripts/ros_sim driver` 并检查启动时显示 `planner=auto`。 |
| 模型在运行但 RViz 只有旧布局 | 核对源码 `my_config.rviz` 后重建 `ego_vehicle_description`，让启动器读到更新的安装副本。 |

维护 AlpaSim 核心时，可查看 [上游项目](https://github.com/NVlabs/alpasim)、[贡献与坐标约定](CONTRIBUTING.md) 和 [运行手册](docs/OPERATIONS.md)。许可证见 [LICENSE](LICENSE)。

<!-- jepa-capture-v1 -->
## 六路 NuRec 数据采集与离线自动标注

只做离线处理时，直接按下方步骤配置标注环境即可。采集新数据需要先跑通统一版 GT 回放。开始采集前请关掉正在运行的 RViz、ROS 桥接、planner、driver、其他录制器和仿真。采集入口直接加载本次 checkout 的 Python 源码，使用已经构建的 Jazzy 消息和 AlpaSim 虚拟环境。此次升级不改消息接口，已部署的机器无需重新编译。全新机器仍按本页开头配置依赖，并确认 Hugging Face 账号能读 NuRec。

### 代码和数据放在哪里

| 仓库内目录 | 职责 | 常用入口 |
| --- | --- | --- |
| `ros2_ws/` | 仿真、控制、录制六路视频和保存原始地图 | `bash ros2_ws/scripts/jepa check`、`collect` |
| `auto_annotation/` | 离线审核、场景划分、地图补存、BEV 生成和预览、交通设施投影、灯色和标志识别 | `bash auto_annotation/run help` |
| `jepa_training/` | 为后续训练预留，暂时只有忽略规则 | 尚无训练入口 |

在仓库根目录运行。首次配置离线工具需要 uv、Python 3.12 和网络，已使用旧版的机器也请执行一次。环境位于 `auto_annotation/.venv/`，模型位于 `auto_annotation/models/`。两者不提交到 Git。录制数据和报告可放在仓库以外，路径直接传给命令。

```bash
bash auto_annotation/run setup
bash auto_annotation/run test
```

已有录制可以直接进入对应的离线步骤。离线工具与录制端共用仓库中的纯 Python 数据读取与一致性检查代码，保留整个仓库即可，无需启动 ROS、仿真或 Edge。旧的 `bash ros2_ws/scripts/jepa` 入口仍会把已有的离线子命令转发到新入口。联合标注使用 `bash auto_annotation/run controls`，仅处理灯色可以继续使用 `bash auto_annotation/run lights`。训练集划分 CSV 已迁到 `auto_annotation/config/`，场景分配不变。

### 第一次试采

```bash
bash ros2_ws/scripts/jepa check
bash ros2_ws/scripts/jepa collect "$HOME/data/data_NuRec_v3" --dry-run
bash ros2_ws/scripts/jepa collect "$HOME/data/data_NuRec_v3" 1 2
bash auto_annotation/run audit "$HOME/data/data_NuRec_v3"
bash auto_annotation/run bev "$HOME/data/data_NuRec_v3" "$HOME/data/bev_NuRec_v3"
```

`check` 检查 ROS、六路话题、依赖和合成测试。`--dry-run` 在数据根目录建立场景清单快照并显示选中数，不下载场景，不启动仿真。`1 2` 是综合清单的闭区间序号，不代表目录后缀。请先确认 `Selected` 的总数和打印的来源目录符合预期。试采两条可以同时检查场景切换和标定更新。

一次 `collect` 自动管理 GT planner、共享 driver、无界面桥接、六路录制器和逐场景 Wizard。只需一个终端。沿用 `ros_sim` 的 GT、6791 端口、六路预设、非线性 MPC 和独立 Docker 子网。相机请求 1900 × 1080，10 Hz，快门 30 ms，实际宽高见各相机索引。每场最多 200 步，按数据本身的可用时长截断。仿真前段有 2.2 秒 GT 预热。执行轨迹可能与记录轨迹不同。保留路线几何，采集时关闭 V5 文字导航，不加载 Edge 权重。

先看 `audit` 的 `errors`、`six`、`longest`、`windows`、`bev_windows` 和 `mesh`，再打开标签目录中每个 clip 的 `preview.png`。预览是中间一帧，绿色十字为自车，前方朝上，左侧朝左。红色和蓝色分别是非静态和静态参与者，灰蓝和暗紫色是两类网格几何，浅灰为车道边界，青色为中心线，橙色为道路边缘，黄色为等待线。可视化颜色有叠放顺序，底层标签逐层保留。

### 按场景审核 NuRec 和 NVIDIA 划分

有了 `collect --dry-run` 或试采保存的 `capture_control/candidates.csv`，即可交叉检查完整清单。只读取录制元数据，不启动 ROS、Docker 或 GPU，也不修改采集快照。请使用当时的输入目录，可以单独指定另一个磁盘存放报告。

```bash
bash auto_annotation/run splits "$HOME/data/data_NuRec_v3" "$HOME/data/jepa_audit"
```

- `--expect-scenes 2369` 可检查本轮目录规模。程序还比对排序后的完整逻辑 ID 集合。参考清单由 AlpaSim 的 `public_2604`、`public_2601`、本地 0.96.0 的 `public_2601` 和 `public_2507` 重建。
- 首选试采目录旁边的探针缓存以及 Hugging Face 缓存。也可用 `--paav-root DIR` 指定先前运行 `paav_jepa_probe.py` 的输出目录，或用 `--split-file FILE` 指定原始 Parquet。缺失时需要本机账号有 [Physical AI AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) 访问权，只下载约 11 MB 的 `splits/alpamayo_aligned.parquet`。
- 三份公开 [AlpaSim 清单](https://github.com/NVlabs/alpasim/tree/cce331e89940a8a5e42160b1fe94dc13fb43ad8d/data/scenes/scene_suites) 缓存到输出目录下的 `suites`。使用 `--suites DIR` 可读取本地的 `curated_train.csv`、`curated_val.csv` 和 `public_2601_eval_filtered.csv`。输入文件均校验固定版本的 SHA-256。加 `--offline` 禁止下载。
- 每次成功后生成独立的 `splits-*` 目录。查看 `summary.json` 的 `catalog_split_counts`、`curated_by_paav` 和 `edge_875_by_paav`。`scene_split.csv` 每个逻辑场景一行，按 `clipgt-` 后的 UUID 关联。资源 UUID 仅用于核对录制版本。一个场景可以有多个发布版本，分版本数量不能直接相加。
- 以 PAI 为基准时保留 `test` 和 `alpasim`，隔离 `unmatched`。若还希望保留完整的 Edge 875 场评测和挑战赛验证集，`strict_candidate_scene_ids.txt` 给出一个保守筛选结果，取 PAI 训练集和挑战赛训练集的交集，再剔除 Edge 评测场景。此筛选只做对照，不自动修改采集或训练划分。空文件表示没有满足三项条件的场景。

各协议按场景 ID 对齐，具体使用的 USDZ 版本可能不同。场景入选不代表地图完整或时间窗口合格，仍需单独运行 `audit`。

### JEPA BEV V2.1 地图留存

已有的六路录制可以原地补齐地图。范围是原始清单的 `scene_index`，包含两端。命令只处理范围内已完成的录制，忽略 `.tmp`。先用前两个试采场景检查结果数量和 ID。

```bash
raw="$HOME/data/data_NuRec_v3"
bash auto_annotation/run maps "$raw" 1 2
bash auto_annotation/run maps "$raw" 1 2 --check-only
```

- 补存先查本机资源与对应版本的 Hugging Face 缓存。可追加 `--usdz-dir DIR` 指定含 `<artifact_uuid>.usdz` 的目录，或用 `--hub DIR` 指定缓存根目录。缺失时使用本机登录凭据分段读取指定发布版本，每个资源最多读取 32 MiB，不自动下载整个 USDZ。`--offline` 只查本机。`--check-only` 只检查已留存的地图，不下载。
- 每个完成目录新增 `map/raw/manifest.json` 和包内实际存在的地图、标定、位姿数据。清单记录场景、资源、录制、划分、来源及成员校验值。数据先暂存，校验通过后整体移入。重复执行只验证，不覆盖已有地图或改写原视频、原验证报告。每次检查另写 `reports/maps-*/summary.json`。不要与采集任务同时运行。
- `PARQUET_LANES` 表示存在可识别车道，`XODR_ONLY` 表示本次只在 OpenDRIVE 找到车道标签，`NO_CONFIRMED_LANES` 需要复核。保留地图不要求 mesh。灯色尚未提取。缺失信息保留为未知。整段自车位姿仅供对齐，训练时避免泄露未来状态。

将来新录制需显式加 `--bev-v2`。先预演，不启动仿真。

```bash
bash ros2_ws/scripts/jepa collect "$raw" --bev-v2 --dry-run
```

该选项使用 `auto_annotation/config/scene_split_v2.csv`，仅选择训练 1,761、验证 220、测试 221 个场景及其指定资源。版本不匹配会报告错误，未分配场景跳过。实际录制时从临时 USDZ 留存地图，并在通过原有采集检查和地图文件校验后完成录制。已录制场景缺地图时先运行 `maps`。本步骤仅保留原始资料，尚未生成 V2.1 栅格或视觉信号。下方不带该参数的命令仍用于原版流程。

### Step 5　统一地图目录与预览 BEV

每个 JEPA clip 的地图都保存在 `map/` 下。新的采集和补存直接使用以下布局。

| 位置 | 内容 |
|---|---|
| `map/vector_map.json` | ROS 导出的车道、道路边缘、交通标志和等待线，路径不变 |
| `map/raw/manifest.json` | 资源、场景、录制与划分信息，原始成员 SHA-256 |
| `map/raw/clipgt/`、`map/raw/map_data/`、`map/raw/map.xodr` | 包中实际存在的地图、标定及对齐资料 |
| `map/mesh/` | 可选的三维静态网格柱和元数据，无 mesh 的场景无需这个目录 |

已经在 Step 4 补过地图时，先迁移再预览。无需启动仿真或重采。以下命令在仓库根目录运行。

```bash
raw="$HOME/data/data_NuRec_v3"
out="$HOME/data/bev_NuRec_v3_step5"
bash auto_annotation/run maps "$raw" 1 2 --migrate
bash auto_annotation/run preview "$raw" "$out" 1 2
```

- `--migrate` 仅移动已验证的 `map_raw` 和可选的 `static_raw`。它在采集锁内逐 clip 校验并在同一文件系统内重命名。中断后可以重跑。内容损坏、身份错误、重定向目录或同类目录新旧并存时拒绝合并该项。逐个目录原子移动，批次不整体回滚。已迁移时输出 `verified`。历史报告里的 `map_raw_verified` 等字段保留原名。未补存的场景先运行上面的 `maps` 命令。
- 旧目录在 `audit`、`bev`、`maps --check-only` 和 `preview` 中仍可读取。预览只读录制目录，在输出目录的独立 `preview-*` 下创建 `index.html`、`summary.json` 和各锚点的 SVG、PNG 和 NPZ。打开终端 `Open` 行给出的本地地址。HTML 可以单独复制到另一台电脑离线查看。
- 英文预览默认进入 **Presentation**。车道面、线和当帧目标框按原始几何绘制，自车历史使用已记录的位姿。**Label grid** 显示实际的 256 × 256 掩码。方向箭头、冲突格和统计始终来自标签。两种模式共用 128 m × 128 m 视窗，新增的显示细节不改变训练分辨率。
- 汇报时可直接插入每个锚点的 `anchor_XXX.svg`。网页中的 **Save SVG** 和 **Save PNG**（3072 × 3072）只导出当前视窗，保留当前模式和勾选的图层。原有的 `anchor_XXX.png` 保留为栅格检查图。已有录制只需重跑 `preview`，无需重采、重建地图或编译 ROS。
- `preview` 默认只选原场景索引 1 到 2。仅处理验证完成且属于固定 V2.1 划分的场景。按自车与参与者快照的时间戳精确相交，在连续的 10 Hz 时间段内用 10 帧历史和 64 帧未来确定合法锚点。每个场景默认均匀抽 5 个，`--frames 1` 取中间，`--frames 0` 导出全部合法锚点。预览只画历史和当前状态。此命令不替代六相机完整性检查。
- `static_map` 是 9 × 256 × 256 的 float32 数组，格长 0.5 m。通道依次是 road_area、road_known、lane_boundary、lane_center、road_edge、wait_line、lane_cos、lane_sin、lane_dir_valid。`static_features_present` 是场景要素可用性。窗口以当前 base_link 为中心，前方朝上，左侧朝左。没有可靠非道路证据时，车道面外的格子标为未知。车道边界取自车道左右边轨，不能推断实线或虚线。
- 同格多条车道的方向两两相差至多 30° 才融合，有更大冲突就只保留道路面。高度以 2.5 m 为试采容差，结合邻接拓扑和附近车道高度筛选，复杂立交仍需人工复核。报告列出方向冲突格、未确定高度格及剔除的异常几何。若原始地图可用，同 ID 同点数的几何按正反两个顺序核验。只有唯一且逐点三维误差不超过 5 cm 的道路边缘才附加原始类别。
- `actor_occupancy` 的 4 个布尔通道分别表示车辆、行人、骑行者和其他。它仅描述当前仿真标注，不含自车。绿色箭头是自车参考点，非车身轮廓。历史轨迹仅供预览。图上可区分显式和隐式等待线。可视化覆盖物不进入 9 通道张量。完整动态标签、可见性与信号灯识别不在此步骤生成。

### Step 6A · 前视图像投影与交通设施关联检查

在仓库根目录运行。使用已完成的六相机录制和 Step 4 已核验的原始地图。只读输入，使用本地标注环境，无需 ROS、Docker、GPU、下载模型或重采。

```bash
raw="$HOME/data/data_NuRec_v3"
out="$HOME/data/bev_NuRec_v3_step6a"
bash auto_annotation/run signals "$raw" "$out" 1 2
```

打开终端 `Open` 行中的本地地址。英文页面优先显示灯头或 STOP 投影，尽量选择有明确车道关联、两个镜头都能投影的目标。用 **Front wide** 和 **Front tele** 切换同一时刻，用左右键或时间轴检查连续帧。选中标记可锁定同一个地图 ID。放大图中的十字线是投影中心，点击目测中心即可查看以原图像素计算的偏差，向右和向下为正。偏差读数只在页面显示。

- 范围按原始 `scene_index`，默认 1 到 2。默认检查所有六相机、ego 和 actors 严格同时间戳的帧。它们可多于满足训练窗口条件的锚点。抽查时可加 `--frames 12`，单帧取中间。一次建议只检查少量场景。
- 默认使用相对于 HTML 的 JPEG 路径。移动原数据或单独复制 HTML 会使图片不可用。需要拷走时加 `--portable` 并复制整个 `signals-*` 文件夹。只复制选中时刻的两张前视原图。每次运行都会建立新目录。
- `summary.json` 保存成功和失败的片段、标定摘要、对应帧数与地图统计。`paired` 只统计同一时刻、同一个地图目标同时投进两路图像的帧。每个片段的 `map_links.json` 保存地图 ID、三维中心和经过核验的车道关系，`projections.jsonl` 每个时间戳一行，含两路投影、等待线参考和位姿模式。`stamp_ns` 保存为十进制字符串，`uv` 是以 JPEG 左上角为原点的像素坐标。`box` 是八个角点全部在画面内时给出的三维包围盒投影外接框。
- 地图总量、中心落入画面的数量和肉眼可辨的数量含义不同。图中空心点为当前相机没有投影中心的地图目标。薄荷绿色高亮有明确关系的车道，白色等待线须与这些车道有可验证的关联。前视图仅投影 ROS 地图显式等待线作几何参考。BEV 俯视图叠加各高度的地图几何，立交处需复核。
- `NO_MAP_OBJECTS` 表示缺少可用灯头和标志几何，`NO_IN_FRAME_CENTERS` 表示选中帧的两路相机里均无目标中心。两者均可查看原图。空记录不等于道路上没有信号灯。只有严格的 R1 STOP 属于 STOP，STOP AHEAD 归为其他标志。此步不推断可见性、灯色、灯头朝向或通行权，不写入训练标签。
- `--axes auto` 从前相机位姿检查光轴，支持 optical 和 FLU。手动指定 `--axes optical` 或 `--axes flu` 仅用于已核实的标定。默认 `--timing auto` 对滚动快门用当前和前一帧位姿近似行列曝光时间，缺少前一帧或快门参数则使用曝光结束位姿。`--timing close` 强制使用曝光结束位姿便于比较。若存在挡风玻璃畸变项或宽高比变化，检查页面的 **Projection details**。
- 若缺少地图，先运行上面的 `bash auto_annotation/run maps`。若时间戳索引、标定、场景或校验不一致，先查 `summary.json` 的 `errors`。有错误时命令返回非零，已成功的片段仍可单独检查。

### Step 6B · 同时识别信号灯和道路标志

在已完成 `setup` 的仓库根目录执行。下例使用 Step 6A 的连续投影报告，初始显示第二个片段的灯头 L31。它仍会处理该片段内所有灯头和两路前视画面中的交通标志。去掉 `--clip test_clip_002` 可以处理该报告中的所有片段。

```bash
bash auto_annotation/run controls "$HOME/data/bev_NuRec_v3_step6a" \
  "$HOME/data/bev_NuRec_v3_step6b" --latest --clip test_clip_002 --focus L31
```

如果有多个版本的投影，`--latest` 会按各份 `summary.json` 的修改时间选择最新一份。请核对终端的输入路径。为了复现实验，可以把第一个路径改为确定的 `signals-*` 子目录并去掉 `--latest`。已有报告可以直接使用，非便携报告需要能按原相对路径找到 JPEG。若没有报告或原始数据已搬家，重新执行以下投影命令。无需重新采集。

```bash
bash auto_annotation/run signals "$HOME/data/data_NuRec_v3" "$HOME/data/bev_NuRec_v3_step6a" 1 2
```

新的 `controls-*` 目录写完后才会发布。出现错误时不保留半份结果。两个页面均为英文，内嵌局部图像，分享前请确认数据权限。

| 输出 | 用途 |
| --- | --- |
| `index.html` | 广角、长焦灯色复核，点击 **Traffic signs** 进入同一片段的标志复核 |
| `signs.html` | 搜索 S 编号、地图 ID 或类型，查看地图与相机结论、重叠程度及冲突，**Unmatched detections** 展示未关联的视觉结果 |
| `summary.json` | 模型版本、校验值、阈值、各片段统计。灯态统计见 `clips[i]`，标志统计见 `clips[i].signs` |
| `test_clip_XXX/lights.jsonl` | 每帧每个投影灯头的两路图像结果、类别分数、候选和时序确认 |
| `test_clip_XXX/sign_inventory.json` | 地图上全部有效标志及关联车道，包括当前视野之外的标志 |
| `test_clip_XXX/signs.jsonl` | `detections` 保存各相机经过筛选的视觉检测，`observations` 保存投影标志的地图类别、图像证据、时序确认与 `map_check` |

按 `scene_id`、`recording_uuid`、`index`、`stamp_ns` 对齐两份逐帧输出。同一地图目标用片段内的类型和 `map_id` 识别。灯头与标志可以有相同数字 ID，L、S 编号仅用于本片段显示。

#### 两个模型与复核规则

- 灯态使用 [Autoware 车用信号灯 MobileNetV2](https://huggingface.co/AutowareFoundation/traffic_light_classifier/tree/527c4905afd8f1bfcc03253529a105f7fa5a6d36)。按 Step 6A 投影在原图裁剪，比较原框与扩边框，保留红灯加绿色箭头等复合结果。该模型的[微调数据来自日本](https://autowarefoundation.github.io/autoware_universe/latest/perception/autoware_traffic_light_classifier/)，需要复核本地数据。
- 标志使用 [JC-Traffic-Sign-Detection 的 YOLO11s 权重](https://huggingface.co/cvtechniques/JC-Traffic-Sign-Detection/tree/2cb01e6788b82d904a1d1e35646e171a1b622fe7/trainv11/weights)，覆盖 21 类美式标志。包括 STOP、YIELD、禁止驶入、禁止左转、禁止右转、行人过街和 15 至 85 每隔 5 一个数值的限速标志。模型类别有限，地图中的普通信息牌、学校标志或特定时段禁转等无法穷举。限速数值保留原类别，不能据此核实单位或适用车道。
- 逐帧独立检测广角和长焦整图。保留得分至少 0.20 且通过重叠抑制的检测。匹配只用几何，要求完整投影框和检测框互为最优，交并比至少 0.25，与次优差至少 0.10。无唯一匹配的检测保留空地图 ID。标志单视角默认要求两框短边均至少 8 像素、得分至少 0.50、前两类得分差至少 0.10。
- 任一可靠视角可以提供单帧 `candidate`。两个可靠视角冲突时为 `unknown`。默认要求同一 ID 连续两帧相隔 100 ms 且类别相同才计入 `confirmed`。不向过去回填，断帧或不确定时从头确认。抽帧报告可能只有候选，复核时建议使用完整 10 Hz 投影。
- `map_check` 仅比较明确可比的类别，输出 `agree`、`conflict`、`family_only`、`not_comparable` 或 `unknown`。地图类别不填充视觉输出。地图 STOP 与视觉 YIELD 会保留冲突，STOP AHEAD 也不能当成 STOP。限速只比较标志大类。无法识别不等于没有标志。
- 初始阈值用于试采。可用 `--sign-threshold` 调整标志得分门槛，用 `--threshold` 调整灯色门槛，用 `--confirm` 调整两者的确认帧数。统计的确认比例只反映覆盖率。此步尚未判定车道通行权、遮挡、朝向或真值，不改原始数据，也不写入训练张量。

#### 首次安装与缓存

`bash auto_annotation/run setup` 下载固定版本的两个模型，并核验文件 SHA-256。首次安装标志检测器需要访问 Hugging Face、PyPI 和 PyTorch 的 CPU 软件源。uv 会临时安装 CPU 版 PyTorch 和 Ultralytics，按固定版本在本地导出 ONNX，核对输出后自动清理临时环境。uv 可能保留下载缓存。模型保存在 `auto_annotation/models/`，不随仓库提交。后续离线推理使用 ONNX Runtime CPU，无需训练、ROS、Docker 或 GPU。仅处理信号灯的机器可以运行 `bash auto_annotation/run setup --lights-only`。

#### 仅识别信号灯

使用 [Autoware 的预训练 MobileNetV2 分类器](https://huggingface.co/AutowareFoundation/traffic_light_classifier/tree/527c4905afd8f1bfcc03253529a105f7fa5a6d36)。`setup` 下载并核对固定版本 ONNX 和标签表的 SHA-256。推理用 ONNX Runtime CPU，不训练模型，不上传图像。以下命令复用上一步的报告，先看第二条记录中的 L31。

```bash
bash auto_annotation/run lights "$HOME/data/bev_NuRec_v3_step6a" \
  "$HOME/data/bev_NuRec_v3_step6b" --latest --clip test_clip_002 --focus L31
```

- `--latest` 按报告的 `summary.json` 修改时间选择，核对终端中打印的输入路径。需要固定输入时直接传一个 `signals-*` 子目录并去掉 `--latest`。默认报告仍要能按相对路径找到原始 JPEG。若已移动数据，按新路径重新运行 Step 6A。也可读 Step 6A 的 `--portable` 报告。
- `--clip` 限制处理的片段，去掉它会处理报告中的所有片段。`--focus` 只决定打开复核页面时显示的灯头。检查灯态切换时用连续的 10 Hz 报告。若 6A 仅抽取了少数帧，请先按上面的默认命令生成连续报告。
- 在终端 `Open` 给出的本地链接查看并列的广角、长焦裁剪和分类结果。重点检查远距小目标、遮挡、夜间光晕、灯色变化和箭头。每个灯头在一帧中只计一次。报告中的确认占比反映覆盖率，准确率需要另做人工抽查。该模型的[微调数据来自日本信号灯](https://autowarefoundation.github.io/autoware_universe/latest/perception/autoware_traffic_light_classifier/)，其他路口的布局可能不同。
- `lights-*/summary.json` 保存运行参数、模型来源和统计。`test_clip_XXX/lights.jsonl` 保存时间戳和每帧的 `observations`，包含地图 ID、车道关联、每个视角的原始分数、单帧 `candidate` 和时序确认的 `confirmed`。没有投影到视野里的灯头不产生观测。英文复核页面内嵌裁剪图，分享前注意数据权限。
- 只处理地图灯头在广角或长焦中的投影。对短边至少 8 像素的完整投影框，分别识别原框和每侧外扩 12% 的框。两个结果一致、分类非 unknown 且得分均至少 0.8 才采用该视角。只有一个视角可靠时可单独使用。两个可靠视角相互矛盾时保留 unknown。
- 同一灯头连续两帧相隔 100 ms 且结果相同才确认。断帧、冲突或未知会重置确认，首帧和切换后的第一帧保留待定状态。只使用当前与历史信息。`--min-pixels`、`--padding`、`--threshold`、`--confirm` 均可调整。这些是试采参数，尚未按本数据集标定。
- 保留红灯与绿色方向箭头同时点亮的组合。单灯的观测和地图的车道关联不足以确认车道通行权，遮挡和灯头朝向也没有自动核验。单独的 lights 命令不做交通标志检测。结果单独保存以供抽查，暂不写入 JEPA 训练张量。

### Step 6C · 信号灯、交通标志和等待线的 BEV 复核

读取已有的 Step 6A 关联表和 Step 6B 联合识别结果。运行时无需启动 ROS、Docker 或 GPU，无需重新下载权重。使用已配置的 `auto_annotation` 环境即可。

```bash
bash auto_annotation/run fusion \
  "$HOME/data/bev_NuRec_v3_step6a" \
  "$HOME/data/bev_NuRec_v3_step6b" \
  "$HOME/data/bev_NuRec_v3_step6c" \
  --raw "$HOME/data/data_NuRec_v3" \
  --latest --clip test_clip_002 --focus L31 --at 13
```

- `--latest` 按 `summary.json` 的修改时间选择包含目标 clip 的最新联合 `controls-*` 报告，再按校验值找回它实际使用的 `signals-*`。复现实验时可以给前两个参数指定确切目录并去掉 `--latest`。仅灯色的 `lights-*` 缺少标志记录，请先运行 Step 6B 的 `controls`。去掉 `--clip` 处理选定报告的所有片段，建议先小批量复核。
- `--raw` 可选。补充道路轮廓、同帧仿真交通参与者和本机相机裁剪。网页通过相对路径访问原始 JPEG，移动报告或录制目录后可能看不到图片。去掉该参数只需要两份报告，仍会生成相同的控制栅格。缺失的相机图像不影响读取已经确认的识别结果。
- `--focus` 和 `--at` 只影响页面初始显示。示例从距离片段起点 13 秒最近的已处理帧查看 L31。所有时间戳都按纳秒精确对齐。每次生成新的 `fusion-*` 目录。遇到身份、投影、帧序、时间戳或时序确认不匹配会停止，先前的报告不受影响。

#### 英文复核页面

打开终端 `Open` 后面的本地链接。用时间轴、左右方向键或播放按钮逐帧观察。选中地图上的灯头或标志，查看双相机证据、灯头历史和关联车道。点击某条车道可查看等待线 ID 和关联的其他灯头。地图范围可切换，`Follow ID` 居中选中设施。`BEV cells` 显示导出栅格的着色预览，底图和车辆仍为矢量。颜色发生重叠时，页面优先显示冲突和重叠标志。数据保留独立的二值通道。

| 复核项 | 解读 |
| --- | --- |
| `Signal evidence` | 仅使用当前帧及更早的观测。车道或等待线所关联的全部灯头均有确认结果，且同为一种单色圆灯时才赋予红、黄或绿。单灯绿色不代表可通行。 |
| `Partial / Compound / Conflict / Unknown` | 依次代表仅部分灯头可用、含方向箭头等组合灯、相机或灯头间冲突、无可靠颜色。组合灯的各个灯泡在 `observations` 的 `elements` 中分开保存。 |
| `Marked / Implicit / No link` | 显式等待线、隐式等待线、无已核验的等待线关联。等待线的标记属性与关系来源分别保存。地图只记录 `unknown` 时保留未指定属性。 |
| `Map coverage` | 分子为具有等待线关联的车道数，分母为关联该类设施的全部车道数，统计整个地图。该比例不反映识别准确率。 |
| `STOP / YIELD` | 地图先验、视觉确认和冲突分别保存。预告标志和停车标志保持区分。地图里没有关联或视觉无法唯一匹配的目标不会自动分配给最近的车道。 |

#### 数据接口

- `summary.json` 保存报告摘要、来源校验值、通道顺序、关联覆盖及状态计数。状态计数包括视窗外的地图关联。每个片段另有以下三份文件。
- `control_graph.json` 保存设施、车道和等待线的地图坐标与双向索引。仅使用 6A 已解析的设施到车道和车道到等待线关系。一条车道有多个等待线候选时，保留全部候选并屏蔽受影响线上的颜色。没有等待线时仍保留车道级证据。未匹配的相机检测可回到 6B 的 `signs.jsonl` 查看。
- `control_frames.jsonl` 每帧一行，包含场景身份、录制 UUID、原始帧序号、纳秒时间戳、位姿、逐设施观测和车道与等待线证据。没有投影的设施不产生视觉观测。使用 `scene_id + recording_uuid + stamp_ns` 配对。地图 ID 均保留类型，L/S 编号只在本片段内有效。
- `wait_bev.npz` 是复核用的等待线图层。每一帧以当前 `base_link` 为原点，车头向上，左正，256 × 256，0.5 m/格。只使用 6A 平面几何，未做高架桥分层或可见性校验。多条线落在同一格时清除该格的单色结果。未标区域不能当成可通行。跨时刻堆叠前需统一到同一个锚点坐标系。该文件不定义最终训练张量或车道通行权。

```python
import numpy as np

with np.load(path_to_wait_bev_npz, allow_pickle=False) as data:
    frame = 0  # Row number in the report
    masks = np.unpackbits(data["packed"][frame], axis=-1, bitorder="little")
    layer = dict(zip(data["channels"].tolist(), masks, strict=True))
    valid = layer["signal_complete"].astype(bool)
    print(data["index"][frame], data["stamp_ns"][frame], int(valid.sum()))
```

`signal_complete` 是可信度规则全部通过的单色观测掩码。`linked_light` 表示具有灯头关联的等待线，`signal_invalid` 表示有灯头关联但无法给出可靠单色的格子。`map_stop`、`map_yield` 和 `seen_stop`、`seen_yield` 分别表示地图与视觉证据，需同时检查 `sign_conflict`、`overlap` 和 `ambiguous_wait`。这些是试采复核规则，后续需根据跨场景抽查决定是否纳入训练。

### Step 6D · 六路原始数据与逐帧标注

使用同一个专用数据目录完成试采、全量采集和离线标注。每个阶段单独启动。以下示例把原始数据和标注保存在机械硬盘，单个 USDZ 临时文件和 Wizard 工作目录沿用仓库的 `runs/`。所有路径都可以按电脑的实际情况改写。示例中的 `dataset` 仅为当前终端的参数简写，无需修改 shell 启动文件。

#### Phase A · 25 个场景的完整试跑

在仓库根目录启动。先退出手工运行的 `ros_sim`、planner、driver、bridge 和 recorder。使用之前已经跑通的 ROS 2、Docker、NuRec 下载权限以及 Step 6B 两个 ONNX 模型。首次配置离线环境时执行一次 `bash auto_annotation/run setup`。已完成 Step 6C 时可跳过这一步。

```bash
dataset="/media/wly/Data/JEPA_NuRec_v3"
bash auto_annotation/run batch pilot "$dataset" --count 25 --require-mount /media/wly/Data
```

- 这条命令先检查挂载点和两个模型，自动启动 GT 跟踪、外部 driver、六路 recorder 和 AlpaSim。采集部分使用 `--bev-v2`，按原有规则从当前 rollout 的 ASL 补回同时间戳的缺失画面。录完后释放仿真进程，逐个处理已成功的场景，最后给出报告并退出。无需启动 RViz 或 Edge。
- `--require-mount` 要求指定磁盘已挂载且数据目录位于其下，防止硬盘缺席时写满系统盘。换电脑可更改这两个路径。在普通系统盘子目录使用时可以省略挂载参数。请留出仓库 `runs/` 临时空间。采集和标注默认保留 8 GiB 可用空间。
- 可选的 `bash auto_annotation/run batch plan "$dataset" --count 25 --require-mount /media/wly/Data` 只写试采清单，不启动仿真。第一次运行可以选择 20 至 30 个。以后省略数量会自动复用。改数量需要另选数据目录。使用新目录时，旧的两个试采 clip 完整保留在原处，本批会独立重录这两个场景。
- `plans/pilot.json` 从 V2 固定划分按发布版本与集合分层选取。每组保留最小场景 ID，余下按固定哈希顺序补足。25 个场景覆盖 26.04 的 15 个和 26.01 的 10 个，包含 train 20、validation 3、test 2。该清单用于验证数据流程，不能代表完整的驾驶难度分布。不得依据测试集模型表现修改划分。
- `raw/capture_control/candidates.csv` 锁定采集时的资源清单。录制顺序沿用原始目录索引，场景以 `scene_id`、资源 UUID、版本核对，不按目录序号划分集合。缺少指定资源时会报告错误，不跨版本替换。
- Ctrl+C 可中断。重复原命令后，已完成的场景按身份跳过采集。已发布的标注需通过原始数据指纹、标注版本、输出校验值和逐帧对齐检查才能复用。连续 3 次采集失败时采集端会提前停止。已完成的片段仍可处理，整批显示 `INCOMPLETE`。若时间戳覆盖不足，可以加 `--pace 0.5` 重试。离线识别使用 CPU，可设置 `--threads 4`。

#### 离线续跑和地图兼容性

已有试采清单且录制已完成时，使用下面两条命令。第一条只在既有清单内补标签，第二条进行逐帧复核。两条命令都不会启动 AlpaSim、ROS 或 Docker。缺少的场景保留为 missing，整批显示 INCOMPLETE。

```bash
dataset="/media/wly/Data/JEPA_NuRec_v3"
bash auto_annotation/run batch pilot "$dataset" --no-capture --require-mount /media/wly/Data
bash auto_annotation/run batch verify "$dataset" --require-mount /media/wly/Data
xdg-open "$dataset/reports/verify/index.html"
```

| 地图状态 | 可用内容和限制 |
| --- | --- |
| PARQUET_LANES | 保留原有 ROS 几何和经核对的 Parquet 设施关联。没有共同车道 ID 的场景另做几何抽查。 |
| XODR_ONLY | 校验 map/raw/map.xodr 与原始清单，使用同一场景下 map/vector_map.json 的地图坐标。保留可用的道路、车道边界、方向、等待线、交通参与者和明确的标志关联。灯色、灯与车道的关联、护栏与高路缘分类标为未知。 |
| NO_CONFIRMED_LANES | 留在异常报告中。无有效车道多边形、地图身份不一致、校验失败或多份车道表互相冲突时不发布标签。 |

XODR 中的道路坐标和信号引用保存在 signals 下的 map_links.json，供后续标定复核。仅使用 ROS 矢量图内部的显式 ID。标志只有中心位置时不推测三维框。前视检测保留在 signs.jsonl 中，无法确认关联的目标保持未分配。新采集的 OpenDRIVE 地图如有可验证的 T_world_base，会在原始清单中保留该矩阵和来源哈希。旧录制无此字段也能使用。

XODR 产品在 scene.json 和 scene_bev.npz 中带有 map_profile 和 unavailable。wait_bev.npz 中的 signal_unavailable 为真，等待线覆盖处 unknown 和 signal_invalid 均为 1，signal_complete 为 0。没有等待线时使用整段的可用性字段。训练和统计时应屏蔽未知通道，不能将全零解释成可通行。static=False 表示缺少可选的静态占用网格，矢量道路仍可用。

旧版 6D 的 Parquet 成果只在已核对的两套源码指纹之间兼容，仍需匹配模型、依赖版本、固定划分、录制内容和输出校验值。summary.json 保留原始 recipes 并单列 recipe_families。再次运行只会复用已通过检查的结果。

试采 verify 默认逐帧复算。核对原始图像索引、位姿、参与者框、静态和动态栅格、车道方向、设施关系、时序确认和等待线栅格。检查 reports/verify/summary.json 中 frames、labeled_frames 和 replayed_frames 是否相同。全量 verify --full 默认进行完整性和对齐检查，可加 --deep 逐帧复算。复算不重新运行视觉模型，验证通过仍需人工抽查识别质量。

若 Parquet 与 ROS 无共同车道 ID，rail_checks 对最多 512 个三维车道边界顶点统计到最近 ROS 边界线段的单向距离。报告包含中位数、P95 与 0.5 m 内比例。采样数为零表示没有可比的三维点。该统计不证明车道身份，也不会自动转移交通规则。

#### 试采验收

```bash
xdg-open "/media/wly/Data/JEPA_NuRec_v3/reports/pilot/index.html"
```

| 结果 | 检查方法 |
| --- | --- |
| `reports/pilot/index.html` | 英文汇总。按场景 ID 筛选，打开每个 clip 的 BEV、Lights、Signs、Map。展开查看本批耗时、字节数、磁盘余量和全量粗估。 |
| `reports/pilot/audit.zip` | 只打包本轮 `summary.json` 和 `clips.csv`，便于发送诊断。包含场景 ID、录制 UUID、校验值和错误摘要，错误可能含本机路径。旧的压缩报告保存在同目录 `history/`。 |
| `reports/pilot/progress.json` | 当前阶段与处理进度。采集状态可查看 `raw/reports/jepa_capture.csv`、`raw/reports/logs/` 和终端输出。逐片段异常另存于报告目录的 `errors.log`。 |
| `PASS` | 25 个目标场景均通过采集及标注完整性检查。六路与 ego、actors 按 100 ms 网格精确取交集，每片段至少 150 帧、覆盖率至少 95%、最长连续段至少 74 帧。标注帧数、时间戳和身份与该交集一致。 |
| `INCOMPLETE` | 查看 `errors` 和 `failures`。区分缺少录制、数据审核失败、标注失败和未执行。原始 `.tmp` 和未发布的临时标注目录不会计入完成数。 |
| 需人工检查 | 确认率不能代替准确率。抽查绿灯、红灯、灯色变化、近处与远处标志以及没有设施的路段。核对车道、等待线、目标框和时间轴。查看 `review_notes` 与 `review_flags`，整批缺少有效视觉证据时先排查。 |

在不启动仿真、不重新推理的情况下，可独立复核当前试采。该命令读取原始图像及标注，并另写 `reports/verify/`。

```bash
bash auto_annotation/run batch verify "/media/wly/Data/JEPA_NuRec_v3" --require-mount /media/wly/Data
```

默认不会覆盖无法复用的标注。先核对对应的原始数据和 `errors.log`。若确认需要重新生成受影响的标注，给原来的 `pilot` 或 `annotate` 命令追加 `--rebuild-invalid`。新标注在同一磁盘上构建并验证后，旧标注移入 `archive/`。原始数据损坏需要单独排查。程序不会删除旧录制、清理其他 Docker 项目或改动 Git 提交。

#### Phase B 和 Phase C · 完成试采验收后单独运行

Phase B 负责采集和原始数据检查。按 `plans/all.json` 处理固定划分中的 2,202 个场景，包含 1,761 个训练、220 个验证和 221 个测试场景。试采 25 个全部完成时，剩余 2,177 个。采集完成后先看 `reports/collect/index.html`。

```bash
bash auto_annotation/run batch collect "/media/wly/Data/JEPA_NuRec_v3" --require-mount /media/wly/Data
```

Phase C 只离线标注。已验证的试采标注可复用。若有缺少的录制，仍会处理可用部分并显示缺口。完成后查看 `reports/annotate/index.html`。需要复核全量数据时用第二条命令，报告位于 `reports/verify-full/`。

```bash
bash auto_annotation/run batch annotate "/media/wly/Data/JEPA_NuRec_v3" --require-mount /media/wly/Data
bash auto_annotation/run batch verify "/media/wly/Data/JEPA_NuRec_v3" --full --require-mount /media/wly/Data
```

#### 每个场景的文件与语义

| 数据目录下的相对位置 | 内容 |
| --- | --- |
| `raw/test_clip_NNN/` | 六路图像和标定、原始状态、地图、身份、采集检查以及精确对齐的 `frames.jsonl`。保留所有原始状态，包括缺少某路图像时的状态。 |
| `annotations/test_clip_NNN/scene_frames.jsonl` | 逐帧原始图像相对路径、ego 与 actors 行号、地图坐标系的自车位姿、交通参与者轨迹 ID、类别、姿态、尺寸与静态标记。框字段顺序见 `scene.json`。 |
| `scene_bev.npz` | 逐帧局部 BEV。道路、车道边界、车道中心、路缘、等待线、方向有效性、护栏和高路缘等掩码，以及按四类划分的仿真参与者占用。另存浮点 `lane_direction` 两通道余弦与正弦。 |
| `signals/` 和 `controls/` | 完整时间轴的 6A 投影与设施关联、6B 灯色和标志识别原始证据、置信度与确认状态。仅使用前广角和前长焦识别设施，六路原图都保留。 |
| `fusion/` | 6C 设施图、逐帧车道与等待线证据和 `wait_bev.npz`。保留 unknown、冲突、多灯及歧义标记。 |
| `complete.json` | 录制身份、输入指纹、模型和代码版本、输出指纹、时间与质量统计。只在单个片段完整写出并复核后发布。 |

`scene_bev.npz` 与 `wait_bev.npz` 的掩码均按 `np.unpackbits(data["packed"][i], axis=-1, bitorder="little")` 读取，名称见各自的 `channels`。每一帧使用当前自车坐标系，车头向上、左侧为正，256 × 256、0.5 米每格。按 `scene_id + recording_uuid + stamp_ns` 关联。跨时刻计算前需对齐到同一参考系。地图未知区域保持未知，仿真参与者真值包含可能被遮挡的目标，视觉灯色和标志属于模型观测。数据未固定历史窗口、预测时长、采样间隔或 JEPA 输入与训练目标。

试采保留四种交互页面，新增全量标注只保留数据。需要复核全量中某个片段时可从已有 6A 与 6B 结果重新生成 6C 页面。整体移动数据时保留相对目录结构。

```bash
dataset="/media/wly/Data/JEPA_NuRec_v3"
clip="test_clip_026"
bash auto_annotation/run fusion "$dataset/annotations/$clip/signals" "$dataset/annotations/$clip/controls" \
  "$dataset/reviews" --raw "$dataset/raw" --clip "$clip"
```

### 旧版采集及恢复

以下命令适用于旧版目录与训练窗口导出。新的 V2 数据请使用上方 Step 6D 入口。

```bash
bash ros2_ws/scripts/jepa collect "$HOME/data/data_NuRec_v3"
bash auto_annotation/run audit "$HOME/data/data_NuRec_v3"
bash auto_annotation/run bev "$HOME/data/data_NuRec_v3" "$HOME/data/bev_NuRec_v3"
```

同一命令可续跑。正常退出并通过校验的 `scene_id` 跳过，失败项按新目录号重试，已有原始 clip 不覆盖。旧四路入口继续沿用四路，请为六路使用新目录。Ctrl+C 可停止，未完成的 `.tmp` 不参与训练。使用终端复用器可在 SSH 断线后继续运行。试采后按 `Raw projection` 核对磁盘余量。这个估计仅按已完成 clip 的文件字节数外推，实际大小和渲染场景、文件系统、失败项、标签及临时空间有关。留出足够余量。

| 选项 | 作用 |
| --- | --- |
| `collect RAW 51 100` | 只采清单第 51 至 100 项 |
| `--manifest /path/to/static_occupancy_scene_candidates.csv` | 首次使用指定的多版本候选清单，须有 `scene_index`、`candidate_rank` 和对应的源 CSV。恢复时沿用数据根目录中的快照 |
| `--pace 0.5` | 将仿真推进速度限制为至多约半速，适合写盘或桥接有丢帧时。默认 1.0，仿真时间仍以 100 ms 递增 |
| `--jpeg-quality 90` | JPEG 编码质量，默认 90。可选 1 至 100，仍为有损编码 |
| `--require-static` | 从第一次采集就要求每个场景有可用的静态几何。缺 mesh 时尝试同场景其他版本，全部失败记入报告 |
| `--work-root /path/to/scratch` | 每次只暂存一个场景的下载和 USDZ。默认在当前仓库的 `runs` 下。Wizard 运行目录仍在 `runs`，结束后清理当次临时文件 |
| `--min-free-gib 8` | 默认每个场景开始前检查原始目录、临时盘和 runs 盘各有至少 8 GiB 空间 |
| `--download-timeout 600` | 单个候选下载和文件检查超时，单位为秒 |
| `--stop-after-failures 3` | 默认连续三个场景失败时结束，防止整晚空跑 |

优先读取 `data/scenes/static_occupancy_scene_candidates.csv`。没有时从当前仓库已有的 `sim_scenes_latest/ sim_suites_latest`、`sim_scenes/ sim_suites`、`sim_scenes_2505/ sim_suites_2505` CSV 配对扫描公开套件。缺少的来源不会自动补全。`capture_control/candidates.csv` 固定本次目录使用的顺序和候选，`scene_index.csv` 只列成功项。若来源不全，先补齐对应的 catalog，再用新输出目录生成快照。每个 `clipgt-...` 场景最多录一次，`artifact_uuid` 标识实际使用的资源，`recording_uuid` 标识一次采集。启动仿真前可换同场景资源，开始后不自动替换。

每个场景新建传感器桥接节点，使标定与该次渲染一致。静态几何直接从本次 USDZ 的 mesh 和 ground mesh 提取到 `map/mesh/`，保留原始高度区间与标志，独立于 ROS 过滤服务。场景缺少网格时默认仍采动态数据，`static_available=false`。不支持的网格格式、空几何、身份冲突会拒绝该候选。这里保存提取的稀疏柱数据，不保留完整 USDZ 或 ASL。后续如要修改原始 mesh 提取算法可能需重新下载。

### 原始数据及质检

- `test_clip_XXX/scene_identity.json`、`capture.json`、`metadata.json` 和 `validation.json` 记录身份、相机配置、质量和分流信息。
- `cameras/{front_wide,front_tele,cross_left,cross_right,rear,rear_right}/` 含逐帧 JPEG 和 `timestamps.jsonl`。`rear` 是左后视，`rear_right` 是右后视。六路相机参数在 `calibration/`。
- `ego/ego_state.jsonl` 和 `actors/current.jsonl` 是标签的动力学来源。原有路线、历史、预测真值、规划输出、执行路径和地图写入逻辑保留，部分辅助话题可能为空，完整记录真值服务不是生成 BEV 的前提。`map/vector_map.json` 存车道、等待线、路缘等。
- `frames.jsonl` 每行按纳秒时间精确关联六张图片和两个状态流。行号从 0 开始。只把相机曝光结束时间、ego 和 actor 消息戳相等的帧列入。时间戳来自现有桥接消息，周车位姿采用仿真导出器在该时刻选取的采样。缺失时间见 `validation.json` 中的 `sync.missing_ns`。
- 默认接收条件包括六路标定与光学坐标正确、图片文件大小吻合、录制队列无丢弃及编码失败、地图身份一致、仿真成功且正常关闭、至少 150 个八流对齐帧、对齐覆盖率至少 95%、最长连续段至少 74 帧。覆盖率分母是最早到最晚收到的流时间之间的 10 Hz 格点数。阈值是这次试验的初始选择，不能证明传感器绝对无丢帧。
- 失败先看 `reports/jepa_capture.csv`、`reports/logs/recorder.log`、`reports/logs/<recording_uuid>/` 以及 `test_clip_XXX.tmp/validation.json`。`audit` 只审计已完成目录，检查标定、时间索引、文件大小、身份、地图及静态几何，不逐张完整解码图像。接收不足时可以改用 `--pace 0.5`。成功项直接跳过，若已完成的数据后来损坏，先隔离损坏项再重采。

### 六路对齐失败时的处理

六路采集优先保留状态。仅给 `/clock`、`/alpasim/ego_state`、`/alpasim/actors/current` 使用深度 256 的 RELIABLE 订阅。图像使用 BEST_EFFORT，控制 ROS 图像传输压力。仿真结束后等待状态计数稳定，持续排空超过 45 秒的采集会标为中断。此策略无法恢复上游没有发送或未送达订阅队列的状态。

`state_pairs` 是两个状态流可精确配对的时间点数，也是后续补图能达到的最高对齐帧数。`state_gap_max_ticks` 是最长连续缺失状态的格点数。各缺口详见 `validation.json` 的 `state_gaps.runs`，每步 0.1 秒。不要跨缺口构建训练样本。

仿真成功结束后，录制器检查自车和周车都有状态的时间点。如果缺少相机图片，会在清理本场临时目录前从同一 rollout 的 ASL 查找原图。仅使用场景、资源 UUID、仿真会话、相机、尺寸和快门结束时间均匹配的原图，按相同 JPEG 配置保存，不插值、不借用邻帧。原有质量要求保持不变。其他 planner 和原四路录制逻辑不受影响。

`validation.json` 中的 `camera_statistics` 是 ROS 录制器接收和保存的计数，`camera_recovery` 记录从 ASL 找回的数量，`sync` 和 `coverage_details` 对应最终检查。恢复的图片在 `timestamps.jsonl` 中标记 `source=rollout.asl`，文件编号可能和时间顺序不同，请以时间索引为准。现场日志找不到精确匹配时，仍按已有数据检查。旧版已清理的 ASL 无法用来补图。

如遇 `sufficient_coverage` 失败，可单独导出纯 BEV 标签。此入口读取正常完成的 clip，也读取已正常结束、身份验证成功且仅因覆盖率失败的 `.tmp`。不会将它们改成采集成功。中断、地图或场景错配等记录会跳过。按 scene_id 去重，完整 clip 优先。输出目录与普通标签目录分开，只有 `windows_bev.csv` 可用于训练，`image_rows` 全部为 `None`。`static_available=false` 表示本场缺少静态 mesh，依然可能包含矢量地图和参与者。

```bash
bash auto_annotation/run audit "$HOME/data/data_NuRec_v3" --bev-only
bash auto_annotation/run bev "$HOME/data/data_NuRec_v3" "$HOME/data/bev_NuRec_v3_states" --bev-only
```

需重新试采六路时，保留现有目录，原命令加 `--pace 0.5` 可减轻主机压力。重试生成新的 clip 序号，按 `scene_id` 对比结果。纯 BEV 导出和原来的采集状态独立。

### 离线标签和训练窗口

`bev` 只读取 raw，输出到独立目录。默认 256 × 256，每格 0.5 m，自车居中。可用 `--size 320 --mpp 0.4 --history 10 --future 64 --stride 2` 等参数生成另一版。已有同一来源、同一配置的标签可跳过重建。换参数请换输出目录。`summary.json` 中 `errors` 应为 0。失败时带 `.partial.csv` 的索引仅供排查，修好后重跑。

| 文件 | 说明 |
| --- | --- |
| `windows.csv` | 历史和未来均有连续六图、ego 和 actor，适合多模态训练 |
| `windows_bev.csv` | 只要求 ego 和 actor 连续，允许某些帧缺图，适合纯 BEV JEPA |
| `test_clip_XXX/bev.npz` | 逐帧压缩 BEV、纳秒时间、对应 `frames.jsonl` 零基行号 `frame_row`（缺图为 -1）、世界坐标自车姿态、周车框、ID、类别和偏移 `ptr`，读取时无需 pickle |
| `test_clip_XXX/meta.json` | 记录坐标、各层位值、来源、配置和静态几何可用性 |
| `test_clip_XXX/preview.png` | 单帧人工抽查 |

每格用一个 uint8 的 8 个独立位保存。位值 1、2 是仿真器的非静态和静态 actor，停车中的动态车辆仍可能属于非静态类。4、8 是有地面参考和其余低置信的静态网格柱。16、32、64、128 对应车道边界、中心线、道路边缘、等待线。用 `(bev & 1) != 0` 取一层，多通道训练前应拆位。周车按带方向的长宽框与网格相交进行栅格化，自车不画入周车层。地图和框使用平面投影，静态柱中心按高度区间与自车高度附近的 [-0.3, 2.5] m 相交筛选。坡道和立交要单独抽查。原始柱可能含重建噪声或停放车辆，不宜与 actor 无条件并成可行驶区域。

以下示例读取第一个连续样本，默认历史 10 帧包含 t0，未来 64 帧为 +0.1 至 +6.4 秒。`bev.npz` 中的栅格以每帧自车为中心。`load_window` 直接用世界坐标周车框重新投影所有帧，固定在 t0 自车坐标，避免多次插值。自车运动来自实际执行的位姿，单位为米和弧度。

```bash
auto_annotation/.venv/bin/python - <<'PY'
import csv, sys
from pathlib import Path
sys.path.insert(0, "ros2_ws/src/alpasim_dataset_tools")
from auto_annotation.grid import load_window

root = Path.home() / "data" / "bev_NuRec_v3"
with (root / "windows_bev.csv").open() as stream:
    row = next(csv.DictReader(stream))
window = load_window(root / row["clip_id"], int(row["anchor"]))
for key in ["bev_history", "bev_future", "ego_history", "ego_action"]:
    print(key, window[key].shape)
print("History image rows", window["image_rows"])
PY
```

`image_rows` 只给历史帧在原始 `frames.jsonl` 的零基行号，缺图返回 `None`。`ego_action` 是 t0 坐标系中的未来执行姿态序列 `[x, y, yaw]`，可作训练时的动作条件，部署时由候选计划替换。按 `scene_id` 分组再划分 train、validation 和 test，防止相邻窗口泄漏。

这些 BEV 是仿真真值，可作为特权监督或单独的完整状态实验。零值只表示没有正标签，不能当作确知空闲或相机可见。当前没有相机遮挡掩码。评估部分观测时要单独构造可见性或输入遮挡，勿把未来 GT、全局未观测参与者直接喂给感知输入。该拓扑下周车是记录回放，单次录制只给出一条已实现未来，不能据此验证其他车辆会如何响应自车不同动作。
