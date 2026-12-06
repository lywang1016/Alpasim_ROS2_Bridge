# 在实验室跑官方 Edge，再跑 ROS 闭环

从 `Alpasim_ROS2_Bridge` 根目录运行。工作站使用 GPU、Docker、ROS 2 Jazzy、Python 3.12、Git LFS、Rust、`uv` 和 `colcon`。首次下载时，Hugging Face 账号需要 Edge 模型和 NuRec 场景的访问权限。此前完成授权的账号，在另一台机器登录后可使用相同权限。

## 1. 跑一次官方 Edge

```bash
bash ros2_ws/scripts/run_official_edge.sh
```

默认使用与个人仓库同级的 `alpasim_official_edge`。首次运行时脚本会准备该官方 checkout，选择同一个停车右转场景，只跑 1 个 rollout、60 个仿真步。此脚本默认关闭评估和视频。已有官方 checkout 在别处时，给脚本传那个目录作为第一个参数。要跑更多步，可再传步数作为第二个参数。

官方 driver 会将 `nvidia/Alpamayo2-Edge` 权重写入脚本打印的 Hugging Face 缓存，Wizard 将场景写入官方 checkout 的 `data/nre-artifacts`。首次出现认证错误时，在脚本打印的官方目录执行 `uv run --no-sync hf auth login`，再重跑。

## 2. 构建 ROS 工作空间并复用缓存

在个人仓库根目录执行。

```bash
python3 ros2_ws/scripts/setup_edge_host.py \
  --official ../alpasim_official_edge --build
```

脚本会从 Hugging Face 缓存找到官方 Edge 模型快照，直接链接到同一份权重文件，使用官方 checkout 的 NuRec 缓存，并复用能运行 Edge 的官方 Python 环境。它还会把 V5 路线索引放进 Docker runtime 可读的本地目录，构建个人仓库的 AlpaSim 环境、gRPC 绑定和 ROS 包。看到 `READY: launch ros2_ws/scripts/edge_ros.` 即可启动。

若官方流程使用自定义绝对 `HF_HOME`，请两个命令都使用同一个环境变量值，或在 ROS 构建命令加 `--hf-home /实际缓存目录`。若实际需要的 USDZ 版本与官方运行命中的版本不同，Wizard 将补取当前配置所需的场景资产。若之前已在本机跑过旧 ROS 版，常规默认命令 `python3 ros2_ws/scripts/setup_edge_host.py --build` 可以复用那套本地模型和场景。

## 3. 启动 ROS 闭环

官方 rollout 退出后，四个终端各执行一行。planner 显示 `EDGE_READY`、driver 开始监听后，再执行最后一行。

```bash
bash ros2_ws/scripts/edge_ros rviz
bash ros2_ws/scripts/edge_ros planner
bash ros2_ws/scripts/edge_ros driver
bash ros2_ws/scripts/edge_ros sim 200 clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716
```

在 planner 终端核对 `candidates=6 navigation=official`、`nav[runtime_instruction]` 及 `selected=…/6`。模型和场景使用的缓存路径会随准备步骤显示。
