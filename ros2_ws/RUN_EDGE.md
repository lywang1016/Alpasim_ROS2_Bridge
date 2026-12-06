# 在一个仓库里运行 AlpaSim 和 ROS 2 Edge

本流程使用这个仓库里的 AlpaSim、ROS 2 工作空间和数据目录。机器需要 Ubuntu 24.04、系统 Python 3.12、ROS 2 Jazzy、`colcon`、`uv`、Rust、Git LFS，以及可以使用 NVIDIA GPU 的 Docker Compose 环境。首次运行需要联网。Hugging Face 账号需要访问 Alpamayo 2 Edge 权重和 NuRec 场景。

## 1. 准备模型和 ROS 2

从 clone 后的仓库根目录运行。

```bash
python3 ros2_ws/scripts/setup_edge_host.py --build --login
```

按提示输入 Hugging Face 的 read token。如果当前终端已有 `HF_TOKEN`，或者在这个 checkout 中登录过，命令可以省略 `--login`。准备完成后显示 `READY: launch ros2_ws/scripts/edge_ros.`。

| 文件 | 相对于仓库根目录的位置 |
| --- | --- |
| 官方 Alpamayo 2 Edge 权重 | `ros2_ws/models/alpamayo2_edge/checkpoint/` |
| 官方 Edge SDK 与推理环境 | `.local/edge-sdk/` 和 `ros2_ws/models/alpamayo2_edge/.venv/` |
| V5 官方导航 | `src/runtime/edge_nav_data/v5_anonymized/` |
| USDZ 场景 | `data/nre-artifacts/`，首次运行该场景时由 Wizard 下载 |
| 仿真日志 | `runs/edge-ros-*/` |

如果当前 checkout 留有旧准备脚本创建的外部链接，准备脚本只解除相应链接并在本 checkout 中准备资产。链接指向的目录不会被删除。模型、缓存、构建文件和凭证由每台机器单独生成，Git 只同步源码。

## 2. 验证一次 GPU 推理

```bash
bash ros2_ws/scripts/edge_ros smoke
```

看到 `GPU_FORWARD_OK` 后可以运行闭环。

## 3. 跑停车右转闭环

四个终端都进入这个 checkout 的根目录，各运行一行。等 planner 显示 `EDGE_READY` 且 driver 开始监听，再启动 `sim`。

```bash
bash ros2_ws/scripts/edge_ros rviz
bash ros2_ws/scripts/edge_ros planner
bash ros2_ws/scripts/edge_ros driver
bash ros2_ws/scripts/edge_ros sim 200 clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716
```

planner 收到请求后会显示 `navigation=official`、`nav[runtime_instruction]` 和 `selected=…/6`。`sim` 终端会打印本轮日志路径。

换场景时，用 `python3 ros2_ws/scripts/setup_edge_host.py --scene clipgt-…` 准备对应的官方 V5 导航，再把同一个 `clipgt-…` 传给 `edge_ros sim`。
