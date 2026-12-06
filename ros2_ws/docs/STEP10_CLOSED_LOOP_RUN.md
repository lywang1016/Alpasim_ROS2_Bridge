# Step 10：Cosmos + Flow 专家接入 AlpaSim

更新：2026-11-15。状态：**开发与 CPU/接口验证完成，等待本机 3090 Ti + AlpaSim 闭环验收**。本次不训练、不更新 VLM 或专家权重。

## 交付和目录

补丁包 `alpasim_cosmos_flow_step10_v1.zip` 按 `/home/wly/projects` 的目录结构组织。只增加以下文件，保留原来的三个控制器、普通 External Driver、配置与正式 README：

| 仓库 | 新文件 | 作用 |
| --- | --- | --- |
| alpasim_ros2_ws | `src/alpasim_planning/alpasim_planning/cosmos_flow_trajectory_planner.py` | 与原三个控制器并列；同时提供模型复制、检查和独立推理 worker |
| alpasim_ros2_ws | `src/ego_vehicle_description/launch/display_sft_slow.launch.py` | 模型专用桥接启动；片段生命周期由慢 driver 明确发布 |
| alpasim | `src/driver/src/alpasim_driver/slow_external_driver.py` | 独立 gRPC 服务，按请求编号和时间等待模型结果 |
| alpasim | `src/driver/configs/external_trajectory_slow.yaml` | 独立服务参数，默认端口 **6790** |
| alpasim | `src/wizard/configs/driver/cosmos_flow_external.yaml` | Wizard 中的外部策略配置与标识 |
| alpasim | `src/wizard/configs/exp/presets/cosmos_flow_slow.yaml` | 四路相机、单 rollout、启动历史、慢运行超时等专用设置 |
| alpasim_ros2_ws | `docs/STEP10_CLOSED_LOOP_RUN.md` | 本说明；不覆盖根目录 README |

模型专用目录是：

```text
/home/wly/projects/alpasim_ros2_ws/models/cosmos_reason2_flow_policy
```

其中 `base/` 是 Cosmos 基底，`stage1/` 是选中的 LoRA 和专用 token 行，`expert/` 是选中的专家，`codec.json` 保存归一化与积分规格，`runtime/sft_alpamayo/` 是从训练工程复制的推理代码，`bundle.json` 是加载配置。

导出只复制所需推理文件，不复制 optimizer、旧 checkpoint、原始数据或数十 GB 的条件缓存。预计需要约 6 GB，脚本会报告实际大小。推理时所有模型权重和推理源码都从这个新目录加载；原训练 `.venv` 只提供 Python 与依赖。

## 一次性安装

在普通 ROS2 终端执行；无需激活训练虚拟环境。以下使用 zsh，bash 用户将 `setup.zsh` 换成 `setup.bash`。

```bash
unzip -o ~/Downloads/alpasim_cosmos_flow_step10_v1.zip -d /home/wly/projects

source /opt/ros/jazzy/setup.zsh
cd /home/wly/projects/alpasim_ros2_ws
source install/setup.zsh
colcon build --packages-select ego_vehicle_description \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.zsh
```

控制器直接运行 `.py`，无需修改 `alpasim_planning/setup.py`。这里只重建车辆描述包，让新 launch 文件进入安装目录。AlpaSim 本次新增的是宿主机 driver 与配置，不改 Runtime 容器代码，无需为本补丁重新构建 Docker 镜像。

如果只单独下载控制器，把它放入表中的 planning 目录；完整慢模式还需要补丁包中的其余文件。

## 复制选中的模型

仍在普通终端执行；复制工具只依赖 Python 标准库。

```bash
python3 /home/wly/projects/alpasim_ros2_ws/src/alpasim_planning/alpasim_planning/cosmos_flow_trajectory_planner.py \
  --export-model \
  --training-root /home/wly/projects/sft_alpamayo_type \
  --expert-checkpoint /home/wly/projects/sft_alpamayo_type/runs/stage2_full/20261112T154206303734Z-full/checkpoint-034628 \
  --model-root /home/wly/projects/alpasim_ros2_ws/models/cosmos_reason2_flow_policy
```

它从专家元数据定位配套 Stage1，当前应是 `checkpoint-001574`，并从训练配置定位已下载的 Cosmos 与 active codec。正常输出 `status: EXPORTED`。不需要挂载原始训练数据来执行这一步，也不会重新下载模型。

目标目录已存在时脚本会停止，避免把不同模型文件混在一起。首次导出失败时临时复制目录会自动清理；成功后反复运行仿真不需要再次复制。

先单独验证模型能够从新目录加载：

```bash
/home/wly/projects/sft_alpamayo_type/.venv/bin/python \
  /home/wly/projects/alpasim_ros2_ws/src/alpasim_planning/alpasim_planning/cosmos_flow_trajectory_planner.py \
  --check-model \
  --model-root /home/wly/projects/alpasim_ros2_ws/models/cosmos_reason2_flow_policy
```

应看到 `@COSMOS_POLICY@` 开头的 ready JSON，`device=cuda`、`trainable_parameters=0`；`runtime_path` 应落在新模型目录的 `runtime/` 下。此命令检查加载后退出，不启动 ROS 或仿真。正式推理仍采用 NF4 / BF16 和原来的视觉预算。

## 每个运行终端的公共准备

后面每新开一个终端，先执行：

```bash
export ALPASIM_ROOT=/home/wly/projects/alpasim
export FLOW_WS=/home/wly/projects/alpasim_ros2_ws
export FLOW_TRAIN=/home/wly/projects/sft_alpamayo_type
export FLOW_MODEL_ROOT="$FLOW_WS/models/cosmos_reason2_flow_policy"
export FLOW_PLANNER="$FLOW_WS/src/alpasim_planning/alpasim_planning/cosmos_flow_trajectory_planner.py"
source /opt/ros/jazzy/setup.zsh
source "$FLOW_WS/install/setup.zsh"
```

同一个 rollout 只运行一个 planner。使用本模型时停止 GT、synthetic、VaVAM 控制器及普通 driver；不要同时启动两个 display launch，它们会监听相同的传感器端口。

## 分终端启动

### 终端一：模型专用桥接和 RViz

```bash
ros2 launch ego_vehicle_description display_sft_slow.launch.py
```

它与普通 display 基本相同，区别是不用“2 秒没收到 GT future 就结束片段”的节点。慢 driver 根据明确的 session start/close 发布 `clip_active`，在等待推理时持续保持当前片段有效。

### 终端二：模型控制器

```bash
python3 "$FLOW_PLANNER" \
  --model-root "$FLOW_MODEL_ROOT" \
  --model-python "$FLOW_TRAIN/.venv/bin/python" \
  --log-dir "$FLOW_WS/runs/cosmos_flow_first_run" \
  --ros-args -p use_sim_time:=true
```

等待日志显示 **Frozen policy ready** 再启动 Runtime。外层节点使用系统 ROS Python，模型 worker 使用训练 `.venv` 的 Python；模型常驻显存，不会每次推理重新加载。这里不需要把 torch 安装到系统 Python。

### 终端三：独立慢推理 driver

```bash
cd "$ALPASIM_ROOT"
uv run --no-sync --project src/driver python -m alpasim_driver.slow_external_driver \
  --config "$ALPASIM_ROOT/src/driver/configs/external_trajectory_slow.yaml"
```

默认监听 `0.0.0.0:6790`。原来的 driver 仍使用原配置及 6789。这个新服务不经过原 `main.py` 的模型 registry，也不读取其 latest-trajectory buffer。

### 终端四：可选数据记录

```bash
export NUREC_DATA_ROOT=/media/wly/Data/closed_loop_runs
ros2 run alpasim_dataset_tools data_batch_recorder
```

目录与原训练数据分开。它会保存四路图像、ego state、规划输出、实际执行路径、路线和可用的评估参考。推理耗时、导航来源、CoC 和完整 30 点结果另外保存在控制器的 `policy_inference.jsonl` 中。

### 终端五：先跑短场景

下面的 IP 使用之前外部 driver 已经能工作的那个宿主机 IP，仅把端口改为 **6790**。`ALPASIM_SFT_DRIVER_ADDRESS` 是慢模式专用变量，不改变原来的 `ALPASIM_DRIVER_ADDRESS`。

```bash
export ALPASIM_SFT_DRIVER_ADDRESS=172.18.0.1:6790
export FLOW_SCENE_ID=替换为你要测试的scene_id
export FLOW_RUN_DIR="$ALPASIM_ROOT/runs/cosmos-flow-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$FLOW_RUN_DIR"
cd "$ALPASIM_ROOT"

uv run --no-sync --project src/wizard alpasim_wizard \
  deploy=local driver=cosmos_flow_external driver_source=external_static topology=1gpu \
  +exp/presets=cosmos_flow_slow \
  "wizard.log_dir=$FLOW_RUN_DIR" \
  "scenes.scene_ids=[\"$FLOW_SCENE_ID\"]" \
  runtime.simulation_config.n_sim_steps=30
```

选择当前场景 catalog 中真实可用的 scene ID。若使用自定义 `all_unique_scenes.csv`，可像已有脚本一样再追加：

```bash
"scenes.scenes_csv=[\"$ALPASIM_ROOT/data/scenes/all_unique_scenes.csv\"]" \
"scenes.suites_csv=[\"$ALPASIM_ROOT/data/scenes/all_unique_scenes.csv\"]"
```

这两行是追加到上面的 wizard 命令末尾，不单独执行。默认 catalog 中已有的场景无需追加。

短测请求约 3 秒仿真，其中约前 2 秒用于积累真实执行历史；首个模型控制步约在启动阶段结束时发生。相机预热期间不调用模型，预热结束后才开始逐步等待模型结果。实际步数仍受 clip 可用时长限制。

新 preset 使用 Hydra 的追加配置入口，**在 topology 后应用**，因此能将 topology 中的并发 4 覆盖为 1；这个合并顺序已测试。不要漏掉 `+exp/presets=cosmos_flow_slow`。

### 短测通过后跑完整片段

保持前四个终端运行，将 `n_sim_steps=30` 改为 `200`，使用新的 `FLOW_RUN_DIR` 再运行 wizard。200 步约对应 20 秒仿真；扣除启动阶段，约有 180 次模型请求。按每次约 6 秒估算，仅推理约 18 分钟，还要加渲染、控制和评估时间；这是估算，不是本轮实测。

preset 将 wizard 的总超时改为 10800 秒，避免原来 600 秒的限制提前结束慢仿真。driver 单次请求超时为 180 秒，控制器观察等待 30 秒、模型推理等待 120 秒。正常的 6 秒推理不会触及这些阈值。

正常结束时 session close 会自动结束记录。手动中断时，先停 Runtime，再在专用 driver 终端按 Ctrl+C，最后停止记录器，让它完成写盘收尾。

## 输入、输出与等待方式

```mermaid
sequenceDiagram
    participant R as Runtime
    participant D as 专用 driver
    participant P as ROS 控制器
    participant M as 冻结模型
    R->>D: 本步观察与 drive(t0)
    D->>P: 请求编号、t0、历史、路线
    P->>M: 12 图、16 点历史、导航
    Note over R,D: 等待期间不推进仿真状态
    M-->>P: 连续控制与 30 点轨迹
    P-->>D: 同一请求编号和 t0 的轨迹
    D-->>R: 转为 map 坐标的轨迹
```

| 部分 | 本次实现 |
| --- | --- |
| 四路相机 | 订阅原有 `/alpasim/camera/{front_wide,front_tele,cross_left,cross_right}/image` |
| 图像历史 | t0−0.4、t0−0.2、t0 秒，时间优先 / 相机顺序，共 12 图；只接受目标时间以前的帧 |
| 自车历史 | 从 Runtime 已提交给 driver 的 ego 观察取最近 16 点 @10 Hz，变换为 anchor ego；不是未来 GT |
| 导航 | 使用 driver 在本步已收到的 Route，而非等待事后发布的 route topic |
| 语言前缀 | 冻结 VLM 自己生成结构化 CoC + Meta-actions，严格停在 trajectory-start |
| 专家 | 冻结 flow expert，默认 10 次采样更新、单条随机样本，无 best-of-N |
| 轨迹 | 既有 codec 反归一化、物理边界裁剪和积分，未来 3 秒 / 30 点 |
| 发布 | `/alpasim/planning/ego/trajectory`，`EgoTrajectory`，base_link，Reliable / Volatile / depth 1 |
| 请求匹配 | session UUID + 唯一 request ID + 精确 t0；producer 携带 request ID，旧结果不会解除新请求的等待 |
| gRPC 返回 | 加入 t0 锚点并转为 map 坐标，保留 30 个未来时间戳，不按墙钟重写时间 |

控制器输出 30 点，专用 driver 直接消费，不必降采样成原控制器的 6 点。其他三个控制器继续使用原来的普通 driver 和输出方式。

Runtime 原来就 `await drive()`，收到结果后才进入本步后续控制和状态提交；新 driver 在 RPC 内等待新轨迹，因此不需要修改所有模式共用的事件循环。专用 preset 的 `realtime_factor=0` 关闭额外墙钟限速，真正的等待来自 RPC 同步。

当前 Runtime 的 route TCP 更新发生在 drive 返回后。新路径直接转发已提交的本步 route，避免“模型等新 route、Runtime 等模型”的循环等待。GT 提交方法不保存或转发任何未来标签。

启动阶段使用 AlpaSim 的 force-GT，用于建立历史。控制器输出为模型来源；汇报时应把启动阶段和模型控制阶段分开，不把前两秒算成模型表现。

## 导航的当前限制

本次默认 `route_heading` 是在线粗粒度近似：取至少 20 m 前方的有效路线点，绝对方位角不超过 10° 时为 straight，至少 25° 时为 left/right，中间范围或无有效点为 unknown/null。文本沿用训练中出现过的短句。

它没有复刻自动标注 Step6 的完整地图分支、自然道路走廊与路口判断。导航质量可能影响首轮闭环结果，日志会明确记录 `runtime_route_heading_v1` 来源。它不读取 GT 未来速度、停车时机或连续目标轨迹。

固定场景可显式指定导航，例如：

```bash
python3 "$FLOW_PLANNER" \
  --model-root "$FLOW_MODEL_ROOT" \
  --model-python "$FLOW_TRAIN/.venv/bin/python" \
  --navigation-action left \
  --navigation-text "Turn left at the upcoming intersection."
```

或用 `--navigation-mode unknown` 明确表示没有导航。第一次建议先使用默认路线条件；后续评估要固定并记录导航方式。

## 常用参数

控制器参数是脚本 CLI 参数，使用 `python3 "$FLOW_PLANNER" --help` 查看完整列表。它们不是 `ros2 param set` 热更新项。

| 参数 | 默认 / 含义 |
| --- | --- |
| `--model-root` | 新的专用模型目录；所有权重从这里读取 |
| `--model-python` | `/home/wly/projects/sft_alpamayo_type/.venv/bin/python` |
| `--device` | cuda；CPU 只用于开发诊断 |
| `--no-4bit`、`--dtype` | 诊断覆盖；正式 3090 Ti 保留 NF4 / BF16 |
| `--sampling-steps` | 默认使用 bundle 的 10；首轮保持原评估设置 |
| `--seed` | 42；每次采样使用 seed + 本场景请求序号，写入日志 |
| `--navigation-mode` | route_heading 或 unknown |
| `--navigation-action`、`--navigation-text` | 人工导航覆盖；自定义文本需同时指定 action |
| `--image-tolerance-ms` | 40；允许目标时刻以前的图像滞后，不接受未来帧 |
| `--observation-timeout-s` | 30 秒，等待四路图像到齐 |
| `--inference-timeout-s` | 120 秒，等待 worker 结果 |
| `--worker-start-timeout-s` | 180 秒，加载模型 |
| `--log-dir` | 默认 ROS 工作空间 runs 下的带时间目录；保存 `policy_inference.jsonl` |
| `--request-topic` / `--response-topic` / `--session-topic` | 默认 `/alpasim/sft/request` / `response` / `session`；需与 driver YAML 一致 |
| `--output-topic` | `/alpasim/planning/ego/trajectory`；需与 driver YAML 的 trajectory_topic 一致 |
| `--export-model` | 一次性复制推理资产；配合 training-root / expert-checkpoint / stage1-checkpoint |
| `--check-model` | 用模型 Python 检查 bundle 加载后退出 |

driver 的 host、port、request_timeout_s 和 topic 在 `external_trajectory_slow.yaml` 中配置，修改后重启专用 driver。Wizard 的相机、启动阶段、步长与总超时在新 preset 中配置，或通过命令行显式覆盖。ROS launch 与现有传感器 YAML 仍负责 15000–15006 的接收端口。

## 检查和结果保存

```bash
ros2 node list
ros2 topic info -v /alpasim/planning/ego/trajectory
ros2 topic echo /alpasim/sft/request --once
ros2 topic echo /alpasim/simulation/clip_active --once
```

观察要点：控制器每次打印仿真 anchor、请求序号和耗时；输出参考时间随仿真步长前进，而不是每次增加约 6 秒。推理等待时 `/clock` 不继续推进；`clip_active` 保持 true。请求包含历史状态，直接 echo 的内容较长是正常的。

保留控制器日志目录、`FLOW_RUN_DIR` 和可选的 recorder 输出。不要用会自动删除临时 wizard 目录的旧批量脚本做本轮汇报素材。

Runtime 若启用了现有 evaluator，会在 rollout 目录生成 `metrics.parquet`，视频是否生成取决于当前 eval 配置。可用 `rg --files "$FLOW_RUN_DIR"` 检查实际文件；不能仅凭仿真退出码宣称指标或视频已经生成。控制器本身没有新增完整评分器。

短测后先检查车辆方向、轨迹可执行性、是否确实进入模型阶段，以及是否发生过错误 / 超时。完整片段结束后再分析碰撞、道路偏离、进度、卡住、舒适性、推理延迟和实际模型控制覆盖率。

## 故障定位

| 现象 | 检查位置 |
| --- | --- |
| 找不到新 launch | 是否重建 ego_vehicle_description 并重新 source install |
| 找不到 slow_external_driver | 补丁是否解压到正确的 AlpaSim 仓库；uv 是否使用该仓库已有的 driver 环境 |
| 首次请求报历史不足 | 是否启用了完整慢 preset；force-GT 启动时间与 100 ms 步长是否被覆盖 |
| Missing past image / Image too old | 四路图像是否都在；新 preset 是否启用 assert_zero_decision_delay；接收端是否已启动 |
| driver 等不到结果 | 控制器是否 ready；topic、Domain ID、请求 token、模型日志与宿主机地址 |
| 模型加载失败 | 先运行 check-model；确认 nvidia-smi、Python 环境、导出文件和 selected checkpoint |
| 模型进程推理超时 | 当前 run 会报错而非复用旧轨迹；排查后重启控制器与本轮仿真 |
| 记录器每 2 秒结束一次 | 是否误用了普通 display.launch.py，或同时启动了两个 display |
| 仿真约 10 分钟就结束 | 是否漏掉慢 preset；原 wizard timeout 是 600 秒 |
| 轨迹到了另一个场景 | 正常匹配逻辑会拒绝旧 session/request；保留两端日志检查，不手动改 producer 绕过匹配 |
| 机器人观测正常但行驶不好 | 接口接通不代表闭环质量通过；同时审查场景、导航近似、停车行为和实际执行轨迹 |

超时、缺输入或非法轨迹会明确报错并中止当前请求，不暗中切换 GT 或重用旧轨迹。第一次只运行一个场景；换场景时保持完整 session start/close，异常中断后按上述停止顺序收尾。

## 已做验证与尚待验证

开发验证 **41 passed，0 failed，0 skipped（19.99 秒）**，覆盖真实 gRPC 等待、超时、旧响应、跨场景并发清理、时间和坐标、RGB stride、ROS 回调、独立 bundle 复制与加载、微型原生 VLM 的 KV 预填充和 flow 采样，以及真实 Hydra 配置合并与旧文件隔离。

ROS 回调测试使用替代的消息/节点外壳；微型 VLM 测试控制生成前缀，实际执行原生 Transformer 预填充和专家网络。它们验证工程链路，不代替真实 DDS、2B 生成质量或驾驶能力。

本执行环境未运行真实 ROS2 / AlpaSim / 3090 Ti 联合闭环。因此 Step10 当前是**待本机验收**，没有新的碰撞率、成功率或闭环质量结论。原 Stage1 / Stage2 训练成果、Step9 结果与权重保持不变。
