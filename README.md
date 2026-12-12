# AlpaSim ROS 2 Bridge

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

源码和六路 RViz 布局随 Git 同步。各 checkout 的大文件、构建产物和凭证由该机器生成。

| 本地位置 | 内容 |
| --- | --- |
| `.local/uv/`、`.local/alpasim-venv/` | 依赖缓存和此 checkout 的 AlpaSim Python 环境 |
| `ros2_ws/build/`、`ros2_ws/install/`、`ros2_ws/log/` | 本地 ROS 构建产物 |
| `.local/edge-sdk/`、`.local/edge-venv/` | 官方 Edge SDK 及独立推理环境 |
| `~/.cache/huggingface/hub/`（或设置的 `HF_HUB_CACHE`） | 官方 snapshot 和模型权重，供同一机器共享 |
| `.local/edge-checkpoint.txt` | 本 checkout 使用的权重路径 |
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
