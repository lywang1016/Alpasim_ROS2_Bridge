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
  && bash ros2_ws/scripts/edge_ros smoke
```

`--login` 会提示输入 Hugging Face read token。已设置 `HF_TOKEN` 或当前机器已登录 Hugging Face 时，可以省略这个参数。脚本用此 checkout 的 `.proto` 生成绑定，并用 `/usr/bin/python3.12` 构建 Jazzy 消息和节点。即使终端激活了 Conda，ROS 构建也使用同一个系统解释器。

Edge 优先复用官方 Hugging Face 缓存里完整的 snapshot。升级时从旧 ROS 工作空间移到 `.local/ros-models/` 的已有官方权重也可以直接加载。若用 `hf download --local-dir` 下载到了单独的目录，首次命令可加 `--checkpoint /实际路径`。脚本记录该目录，`planner` 和 `smoke` 会直接从它加载。`GPU_FORWARD_OK` 表示模型已完成一次 GPU 推理。

## Edge 模型闭环

用四个终端，各执行一条命令。前三个终端启动后，等 planner 显示 `EDGE_READY`、driver 开始监听 `6791`，再执行第 4 条。

| 终端 | 命令 | 用途 |
| --- | --- | --- |
| 1 | `bash ros2_ws/scripts/edge_ros rviz` | 启动 ROS bridge、车辆模型和 RViz2 |
| 2 | `bash ros2_ws/scripts/edge_ros planner` | 加载 Edge 模型，接收观测并输出轨迹 |
| 3 | `bash ros2_ws/scripts/edge_ros driver` | 启动外部 driver，连接 AlpaSim 和 ROS planner |
| 4 | `bash ros2_ws/scripts/edge_ros sim 200 clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716` | 启动示例停车右转场景 |

第一个场景启动时 Wizard 下载 USDZ 并准备所需 Docker 镜像。仿真开始后 RViz 才会收到相机图像。planner 日志里的 `navigation=official`、`nav[runtime_instruction]` 和 `selected=…/6` 分别对应导航模式、当前指令来源和六选一的轨迹结果。终端 4 输出本轮日志目录 `runs/edge-ros-*/`。

### 更换场景和规划选项

选择场景目录中提供六路相机、且有公开 V5 导航索引的 `clipgt-…`。先为该场景准备导航，再把相同的 ID 交给 `sim`。`sim` 的第一个位置参数是仿真步数，默认每步 0.1 s。实际运行耗时取决于渲染和推理。

```bash
scene=clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716
/usr/bin/python3.12 -Es ros2_ws/scripts/setup_edge_host.py --scene "$scene"
bash ros2_ws/scripts/edge_ros sim 200 "$scene"
```

| planner 参数 | 含义 |
| --- | --- |
| `--navigation-source official` | 默认。用 runtime 提供且与请求时间匹配的 V5 导航文本 |
| `--navigation-source geometry` | 根据当前 route 几何生成导航文本，适用于消融实验 |
| `--candidates 1` 或 `--candidates 6` | 默认生成 6 条候选轨迹，再按横向连续性选择要执行的轨迹 |
| `--seed N` | 设置用于对照实验的随机种子 |

Edge 预设在起步阶段用 2.5 s 的记录轨迹预热历史观测，之后交由 planner 接管。单条模型轨迹为 64 个未来点，间隔 0.1 s。当前 `edge_ros sim` 用于交互观察，默认关闭批量评估；比较模型时记录场景 ID、导航模式、候选数、随机种子和接管后的结果。

## GT 真实轨迹回放

要查看记录车辆在同一场景中怎样行驶，使用 `gt_ros` 启动 GT 回放。四个终端均从仓库根目录执行。先结束上一轮场景和控制进程，再按表启动；终端 3 监听 `6789` 后再启动终端 4。

| 终端 | 命令 | 用途 |
| --- | --- | --- |
| 1 | `bash ros2_ws/scripts/gt_ros rviz` | 启动 ROS bridge、车辆模型和六路相机 RViz 布局 |
| 2 | `bash ros2_ws/scripts/gt_ros planner` | 运行 `ground_truth_replay_planner`，发布记录的未来轨迹 |
| 3 | `bash ros2_ws/scripts/gt_ros driver` | 启动普通外部轨迹 driver，监听 `6789` |
| 4 | `bash ros2_ws/scripts/gt_ros sim` | 运行默认停车右转场景，执行 GT 规划轨迹 |

默认场景为 `clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716`，运行 200 步。运行过程中，GT planner 通过 `/alpasim/ground_truth/ego/future_trajectory` 获取记录的未来轨迹，将其转换到当前自车坐标系，再发布到 `/alpasim/planning/ego/trajectory`。实际车辆由仿真控制器跟踪这些规划点，因此执行路径可能存在跟踪误差。

入口自动选择本仓库的 AlpaSim 环境，并加载系统 Jazzy 和本地 ROS 工作空间。GT planner 使用系统 Python，同时保留 ROS 所需的 `PYTHONPATH`。GT 预设启用记录真值发送、六路相机和外部控制，沿用 2.5 秒记录轨迹预热。目标仿真倍率为 1.0，实际速度还受渲染耗时影响。每轮日志输出到 `runs/gt-ros-*/`；普通 driver 的配置输出到 `runs/gt-driver/`。

### GT 回放参数

| 命令或参数 | 含义 |
| --- | --- |
| `gt_ros sim [steps] [scene_id] [Hydra overrides...]` | 默认 200 步、示例场景；每步 0.1 秒 |
| `gt_ros planner [ROS arguments...]` | 默认启用 `use_sim_time`，可以继续传入 ROS 参数 |
| `gt_ros driver [Hydra overrides...]` | 调整普通外部 driver 的配置 |
| `gt_ros --help` | 查看入口用法 |

例如，将 GT planner 的输出窗口设为 4 秒，并将当前场景运行 150 步。

```bash
bash ros2_ws/scripts/gt_ros planner --ros-args -p use_sim_time:=true -p trajectory_horizon_s:=4.0
bash ros2_ws/scripts/gt_ros sim 150 clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716
```

更换场景时，把 `sim` 的第二个位置参数换成相应的 `clipgt-…`。场景需提供 `surround_6cam` 使用的六个视角；使用官方导航索引的场景，可按上文先运行 `setup_edge_host.py --scene 场景ID` 准备相关资源。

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
| `/alpasim/edge/session`、`/alpasim/edge/request`、`/alpasim/edge/response` | Edge 会话、推理请求和错误响应 |
| `/alpasim/route/model_navigation_text` | 带时序信息的官方导航文本 |
| `/alpasim/route/map`、`/alpasim/route/model_input` | 地图路线及自车坐标系的 route 点 |
| `/alpasim/planning/ego/trajectory` | planner 给 driver 的未来轨迹 |
| `/alpasim/ego/executed_path` | 本轮实际执行路径 |
| `/alpasim/map/markers`、`/alpasim/actors/markers`、`/alpasim/navigation/markers` | RViz 地图、交通参与者与导航可视化 |
| `/alpasim/map/get_vector_map` | 请求缓存的矢量地图 |
| `/alpasim/navigation/get_ground_truth_ego_trajectory` | 使用记录轨迹的回放、数据采集与评估接口 |

用 `ros2 topic list` 和 `ros2 topic hz /alpasim/camera/rear_right/image` 检查是否有图像流。直接调用 `ros2` 命令前，在 Bash 中加载 `source /opt/ros/jazzy/setup.bash` 与 `source ros2_ws/install/setup.bash`。

### 保存六路相机布局

受 Git 管理的配置是 `ros2_ws/src/ego_vehicle_description/rviz/my_config.rviz`。`edge_ros rviz` 从 ROS 包的 `share/ego_vehicle_description/rviz/` 目录加载安装后的文件。调整布局后，用 RViz 的 **Save Config As** 保存到上述源码路径，再 `git add` 该文件。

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
| `src/driver/` | Edge 和普通外部轨迹 driver 及其端口、超时和话题配置 |
| `ros2_ws/src/alpasim_bridge/`、`ros2_ws/src/alpasim_msgs/` | ROS 数据桥接、消息和服务 |
| `ros2_ws/src/alpasim_planning/` | Edge planner、独立推理 worker、轨迹选择与回放 |
| `ros2_ws/src/ego_vehicle_description/` | URDF、RViz 布局与启动文件 |
| `ros2_ws/src/alpasim_dataset_tools/` | 数据采集与 clip 管理 |
| `ros2_ws/scripts/` | 主机准备、`edge_ros` / `gt_ros` 运行入口和录制脚本 |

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
| planner 一直停在 `EDGE_READY` | 查看 driver 是否监听 `6791`、Wizard 是否启动成功、Docker 内能否访问配置的宿主机地址。默认 driver 地址为 `172.18.0.1:6791`。 |
| 提示缺图像帧 | 确认场景实际提供六路相机，检查相机话题和 `surround_6cam` 预设。 |
| GT 回放报 `submit_navigation` 未实现 | 确认普通 driver 的 `EgoDriverService` 已包含 `submit_navigation`，然后重启 driver。 |
| 模型在运行但 RViz 只有旧布局 | 核对源码 `my_config.rviz` 后重建 `ego_vehicle_description`，让启动器读到更新的安装副本。 |

维护 AlpaSim 核心时，可查看 [上游项目](https://github.com/NVlabs/alpasim)、[贡献与坐标约定](CONTRIBUTING.md) 和 [运行手册](docs/OPERATIONS.md)。许可证见 [LICENSE](LICENSE)。
