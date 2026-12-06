# Alpamayo 2 Edge 接入六相机 ROS2 闭环

Edge planner 订阅六路实拍式仿真相机，从当前 drive 请求取历史姿态及导航路线，调用 NVIDIA 的 Alpamayo 2 Edge 公开模型，把 64 个预测姿态发布为现有的 `alpasim_msgs/EgoTrajectory`。Edge driver 收到本次请求的轨迹后才让 AlpaSim 前进一步。RViz 沿用本机的六相机配置。

## 一次性安装

在 Ubuntu 24.04、ROS2 Jazzy 的普通终端运行。已安装的六相机桥接、单场景运行环境、慢模式 display 和 Hugging Face 权重用于本次接入。

```bash
cd ~/Downloads
unzip -o alpamayo2_edge_ros2_controller.zip
cd edge_ros2_controller
python3 install.py
bash ~/projects/alpasim_ros2_ws/scripts/edge_ros smoke
```

安装器把本机已下载的模型文件、tokenizer 和 processor 逐文件复制到 `/home/wly/projects/alpasim_ros2_ws/models/alpamayo2_edge/checkpoint/`，解引用 HF 缓存的软链接。首次安装从 NVIDIA 的独立推理源码仓库取得代码，保存到同目录下的 `runtime/`，记录源码 commit，并用其 `uv.lock` 安装到这个模型自己的 `.venv/`。推理只加载此处的副本，worker 使用离线模型加载。权重本身约 5.3 GB，独立环境和首次安装时的 uv 缓存还要额外的磁盘空间。默认源码引用为安装时的 `main`，可用 `--source-ref <commit>` 指定源码版本。

若安装器找不到权重，可以沿用之前下载模型的终端，直接向 Hugging Face 查询已有的本地快照。

```bash
cd ~/projects/alpasim_official_edge
edge_snapshot="$(uv run --no-sync python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("nvidia/Alpamayo2-Edge", local_files_only=True))')"
python3 ~/Downloads/edge_ros2_controller/install.py --checkpoint-source "$edge_snapshot"
```

也可以在解压目录显式指定包含 `config.json` 和权重索引的目录。以下命令中的路径需换成你的实际路径。

```bash
python3 install.py --checkpoint-source /实际位置/Alpamayo2-Edge
```

已有独立仓库 `NVlabs/alpamayo2-edge` 的本地副本时，可加 `--source-dir /实际位置/alpamayo2-edge` 复制这份源码。若两个工程位置不同，可加 `--workspace /实际位置/alpasim_ros2_ws --alpasim /实际位置/alpasim`。路径保存在工作空间内；启动脚本无需 shell 启动文件里预设这些路径。首次安装需要已有的 uv，可复用下载缓存。再次执行会复用已完成的模型和源码副本。

`smoke` 在 GPU 上用合成六相机输入做一次真正的模型前向，期望输出 `GPU_FORWARD_OK ... frames=22 poses=20 future_points=64`，随后退出并释放显存。这个结果验证依赖、权重、输入和输出形状。驾驶质量由下面的真实场景测试。

## 在右转场景运行

先结束上一次 Wizard、driver、planner 和 bridge。开四个终端，各运行一条命令，第四条最后执行。

| 终端 | 命令 | 就绪信号 |
| --- | --- | --- |
| 1 | `bash ~/projects/alpasim_ros2_ws/scripts/edge_ros rviz` | 现有慢模式 bridge、RViz 已启动 |
| 2 | `bash ~/projects/alpasim_ros2_ws/scripts/edge_ros planner` | `EDGE_READY` 打印本地权重目录和 GPU |
| 3 | `bash ~/projects/alpasim_ros2_ws/scripts/edge_ros driver` | 监听 `0.0.0.0:6791` |
| 4 | `bash ~/projects/alpasim_ros2_ws/scripts/edge_ros sim 200` | Wizard 启动一次闭环 rollout |

默认场景 `clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716`，即上一次观察停车右转的场景。用 `sim 60` 可先测短片段，`sim 200` 请求最多约 20 秒仿真时间，实际长度受场景覆盖限制。开始约 2.5 秒用于 GT 引导以积累图像和姿态。此后在终端 2 看 `published request=... points=64 span=6.4s`，在终端 3 看同一时刻的 `sim_us=... inference_wait=...`。二者连续递增表明仿真实际在消费新轨迹。RViz 中可以同时看规划线和实际执行路径。此启动方式跳过 dataset recorder、rosbag 和离线评估，Wizard 自己的运行文件保存在命令打印的临时目录。每次请求的图像交换文件随请求完成清理。

更换场景时使用 `edge_ros sim 200 clipgt-场景UUID`。容器访问宿主机沿用之前的 `172.18.0.1`，Edge 端口为 `6791`。地址不同可把覆盖参数追加到第 4 个终端，例如：

```bash
bash ~/projects/alpasim_ros2_ws/scripts/edge_ros sim 200 \
  clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716 \
  'wizard.external_services.driver=["172.17.0.1:6791"]'
```

若同一场景在你的 fork 中需额外的 catalog/suite overrides，可在同一位置追加上次 GT 回放时用的对应参数。

## 输入和输出

| 官方 camera ID | ROS2 图像 topic | 每次使用的相对时刻（秒） |
| --- | --- | --- |
| 0 | `/alpasim/camera/cross_left/image` | −1、−0.1、0 |
| 1 | `/alpasim/camera/front_wide/image` | −2、−1、−0.5、−0.1、0 |
| 2 | `/alpasim/camera/cross_right/image` | −1、−0.1、0 |
| 3 | `/alpasim/camera/rear/image`（左后） | −1、−0.1、0 |
| 5 | `/alpasim/camera/rear_right/image` | −1、−0.1、0 |
| 6 | `/alpasim/camera/front_tele/image` | −2、−1、−0.5、−0.1、0 |

使用 RGB、桥接消息的真实曝光结束时间、官方 `camera_pixel_bounds` 和 processor。当前渲染配置为每路 854×480。按请求锚点选择真实图像；容许单时刻 40 ms 抖动，排除锚点以后的曝光。光学坐标系、帧数或历史覆盖异常会在 planner 终端报出具体位置。

20 个自车历史姿态覆盖 −1.9 至 0 秒。先按仿真时间取样，再将三维位置与旋转统一变换到 t0 的 `base_link`。与这些姿态属同一请求的几何路线被转换为英文指令。实时打印 `nav[runtime_route_geometry]='Turn right in 20m'` 一类实际输入。方向由路线切线在车体坐标中的转角估算，较大弯道也可能被判断成转弯。当该请求没有有效路线时，日志标出 `no_current_route` 或 `insufficient_route`，输入为 `Follow the road`。运行已有场景时先使用默认的动态导航。需要固定指令做单变量实验时，可在终端 2 指定 `planner --nav-text "Turn right at the next intersection"`，这条文字会持续整个 rollout。

| 接口 | 类型或约定 |
| --- | --- |
| `/alpasim/edge/session` | `std_msgs/String`，带 session UUID 的开始或结束事件 |
| `/alpasim/edge/request` | `std_msgs/String`，包含 request ID、仿真锚点、观测历史及同锚点路线 |
| `/alpasim/edge/response` | `std_msgs/String`，将本次请求的推理异常传回 driver |
| `/alpasim/planning/ego/trajectory` | `alpasim_msgs/EgoTrajectory`，`source=2`，`producer=alpamayo2_edge/<request_id>`，车体坐标，未来 0.1 到 6.4 秒共 64 点 |

位置和姿态均来自模型，速度、加速度和偏航角速度由相邻姿态差分。driver 匹配策略名称、请求 ID 和锚点后，将各预测姿态与当前自车位姿做三维刚体变换，向 runtime 返回当前锚点和完整的 64 个世界坐标姿态。每 0.1 秒仿真时间重新规划一次。推理超时或观测缺失会结束当前请求并输出原因。

## 采样与对比

默认采用官方独立推理示例的单候选方式、BF16、SDPA、10 个扩散步骤和最多 256 个生成 token。种子从 43 开始按请求序号递增。选择 `planner --candidates 6` 时生成六条候选，控制器实际执行在 64 个 XY 位置上与其他候选平均距离最小的一条。这是本接入层定义的选择方法；它会返回一条真实预测，且不读取未来真值。启动时决定候选数，耗时与峰值显存以本机实测为准。

对比官方 AlpaSim 视频时，请同时记录相机分辨率和车头渲染、导航来源、候选数及选轨规则。官方公开闭环 preset 使用六候选、匿名化的已记录转向导航和官方车头纹理。本测试使用本机 ROS 相机及动态几何路线，第一次运行的目标是验证模型能持续驱动这一套闭环。

## 文件与入口

| 位置 | 用途 |
| --- | --- |
| `alpasim_ros2_ws/src/alpasim_planning/alpasim_planning/alpamayo2_edge_trajectory_planner.py` | 与现有控制器并列的 ROS 节点 |
| 同目录的 `edge_observations.py` | 六相机选择、历史位姿、导航和轨迹量计算 |
| `alpasim_ros2_ws/models/alpamayo2_edge/` | `checkpoint/`、`runtime/`、独立 `.venv/`、常驻 GPU 进程的 `edge_worker.py` |
| `alpasim_ros2_ws/scripts/edge_ros` | 为每个终端加载 Jazzy 和本工作空间环境 |
| `alpasim/src/driver/src/alpasim_driver/edge_external_driver.py` | Edge 专用宿主机慢推理服务 |
| `alpasim/src/driver/configs/edge_external.yaml` | 端口、请求超时、ROS topics |
| `alpasim/src/wizard/configs/driver/edge_ros_external.yaml`、`exp/presets/edge_ros_slow.yaml` | 外部服务、锁步控制、GT 预热等参数 |

启动脚本从源码运行 planner，安装后可立即使用。若也想使用标准 `ros2 run` 命令，安装器已为现有 `setup.py` 添加一个 console entry。在 zsh 中只重建规划包即可：

```zsh
cd ~/projects/alpasim_ros2_ws
source /opt/ros/jazzy/setup.zsh
source install/setup.zsh
colcon build --packages-select alpasim_planning
source install/setup.zsh
ros2 run alpasim_planning alpamayo2_edge_trajectory_planner --ros-args -p use_sim_time:=true
```

其它可调参数可用 `python3 src/alpasim_planning/alpasim_planning/alpamayo2_edge_trajectory_planner.py --help` 查看。图像选择和位姿计算用系统 Python 的 NumPy/SciPy；如系统缺包，Ubuntu 软件包名为 `python3-numpy python3-scipy`。如果日志只到 `EDGE_READY`，核对第四个终端使用 `driver=edge_ros_external`、预设 `edge_ros_slow`，以及 driver 正在监听 6791。如果出现某个后视相机的 `No exposure`，检查 RViz 中该 topic 的实际帧，并确认当前 Wizard 启动命令包含 `+ros2_sensors=surround_6cam`。

压缩包自带 CPU 回归测试，解压目录中运行 `python3 -m unittest discover -s tests -v`。用合成观测与替身节点检查两次连续请求的实际回调、话题数据转换及坐标方向。本包在开发环境中尚未做实机 CUDA 或真实 ROS2 rollout 验证。

官方参考资料：[独立模型与 Python API](https://github.com/NVlabs/alpamayo2-edge) · [模型权重](https://huggingface.co/nvidia/Alpamayo2-Edge) · [官方闭环设置](https://github.com/NVlabs/alpasim/blob/main/docs/model_notes/ALPAMAYO2EDGE.md)
