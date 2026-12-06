# GT 批量重采集：可靠场景身份、显式路径与固定测试场景

更新：2026-11-15。当前交付完成采集代码和索引工具，尚未在用户 GPU / 真实 ROS2 / AlpaSim 中重采集验收。评价器和官方 Edge planner 按计划留到后续。

## 本次保存什么 ID

目录仍然使用 `test_clip_001`、`test_clip_002`，不把 UUID 拼进目录名，保持现有自动标注工具兼容。每个完成的目录新增 `scene_identity.json`，同时在 `metadata.json` 和 `validation.json` 保存来源字段。

| 字段 | 含义 | 用途 |
| --- | --- | --- |
| `scene_id` | 逻辑场景 ID，例如 `clipgt-00040136-e651-4abd-991d-0655ccda9430` | 启动 AlpaSim、跨发布版本去重、确定数据划分 |
| `artifact_uuid` | 综合列表中本次实际选中的 USDZ 资源 UUID | 精确确定发布版本与资源；不一定等于 scene_id 中的 UUID 部分 |
| `recording_uuid` | 本次采集尝试的唯一编号 | 把批量脚本的一次运行与 recorder 保存结果对应 |

同一逻辑场景可以在多个 release 中有不同 artifact_uuid。本流程以 **scene_id** 保证每个有效完成的 clip 对应一个唯一逻辑场景，而不是把不同发布版本重复采集。`release`、`source_name`、`source_suite_id`、`catalog_name`、Hugging Face revision 与 USDZ 文件名也会保存。

示意目录：

```text
data_NuRec_v2/
  scene_index.csv
  capture_control/
  reports/
  test_clip_001/
    scene_identity.json
    metadata.json
    validation.json
    cameras/
    calibration/
    ego/
    actors/
    route/
    map/
```

`scene_identity.json` 中可直接查 `scene_id`、`artifact_uuid`、`release` 和 `scene_verified`。索引和身份只用于溯源、划分和选仿真场景，不会加入现有 VLM 的观察 prompt。

## 安装补丁

这是一个完整补丁，需一起安装新增的 helper；不要只复制 recorder 或 shell launcher 单个文件。

在普通 ROS 终端执行，无需激活训练 `.venv`：

```bash
unzip -o ~/Downloads/alpasim_scene_capture_v1.zip \
  -d /home/wly/projects/alpasim_ros2_ws

source /opt/ros/jazzy/setup.zsh
cd /home/wly/projects/alpasim_ros2_ws
colcon build --packages-select alpasim_dataset_tools
source install/setup.zsh
```

bash 用户把 `setup.zsh` 换成 `setup.bash`。补丁只修改此 GT 采集流程涉及的 recorder、配置和脚本，保留原 GT / synthetic / VaVAM / Cosmos planner、普通和慢 driver、AlpaSim Runtime 及正式根 README。

## 路径全部由命令显式提供

不再读取 `ALPASIM_ROOT`、`NUREC_DATA_ROOT` 或 `load_local_paths.sh` 作为本流程的路径配置。也没有写死 `/home/wly` 或 `/home/lab` 的运行代码。

下面的例子选择新目录 `/media/wly/Data/data_NuRec_v2`，与旧采集分开。另一台电脑只需替换命令中的实际路径，且 recorder 与 batch 的 `output_root` 必须一致。标准 ROS setup 仍需 source；不用额外 export 自定义路径变量。

新流程默认拒绝混入不含 `scene_identity.json` 的旧完成 clip，不自动重标旧数据，也不自动删除旧目录。可以使用任意空目录作为这次重采集的根目录。

## 综合场景列表

可以继续使用原来的 `static_occupancy_scene_candidates.csv`。旧列表中的 catalog 绝对路径在另一台机器不存在时，会按文件名到显式 `--alpasim-root` 下的 `data/scenes` 查找，并核对实际选中的 UUID / scene_id。

如果需要重新生成综合列表：

```bash
python3 /home/wly/projects/alpasim_ros2_ws/scripts/generate_static_occupancy_scene_candidates.py \
  --scenes-dir /home/wly/projects/alpasim/data/scenes
```

默认输出到该目录的 `static_occupancy_scene_candidates.csv`；可用 `--output /absolute/file.csv` 改位置。新列表保存相对 catalog 路径，搬到另一台电脑更方便。仍融合现有 2604、2601、旧本地 2601 与 2507 来源；不可用的 catalog pair 会明确打印，不假称已覆盖它。

候选列表按 scene_id 分组。下载选择沿用原脚本的 2601（含本地旧 2601）→2604→2507 回退顺序；一次资源成功下载后，只启动该逻辑场景的一次仿真。仿真或录制失败不会换另一个版本重复跑，修复后可重跑同一范围。

## 按原来的五个终端启动

每个 ROS 终端先按原习惯 source `/opt/ros/jazzy/setup.zsh` 和 `/home/wly/projects/alpasim_ros2_ws/install/setup.zsh`。

### 终端一：普通桥接与 RViz

```bash
ros2 launch ego_vehicle_description display.launch.py
```

这是 GT 数据采集，使用原普通 display；Cosmos 慢推理的 launch 不参与本轮。

### 终端二：播放未来真实轨迹的 planner

```bash
ros2 run alpasim_planning ground_truth_replay_planner \
  --ros-args -p use_sim_time:=true
```

### 终端三：原来的普通 external trajectory driver

原本已经能运行的命令可以继续使用。完整显式路径示例：

```bash
uv run --no-sync --project /home/wly/projects/alpasim/src/driver \
  python -m alpasim_driver.main \
  --config-path=/home/wly/projects/alpasim/src/driver/configs \
  --config-name=external_trajectory
```

本流程使用原端口 6789；不启动 Cosmos 专用 6790 slow driver。外部 driver 的 Docker 可达地址默认沿用 `172.18.0.1:6789`，不同机器可在下一条 batch 命令中用 `--driver-address` 指定。

### 终端四：recorder，显式指定保存目录

```bash
ros2 run alpasim_dataset_tools data_batch_recorder \
  --ros-args -p output_root:=/media/wly/Data/data_NuRec_v2
```

不需要设置 NUREC_DATA_ROOT。参数也可直接写入 package 的 `config/data_batch_recorder.yaml`，但示例优先使用命令行。默认 `require_scene_identity=true`，因此 recorder 会等待批量脚本为本次场景提供来源信息，拒绝无来源的 clip。

### 终端五：先试采前三个逻辑场景

```bash
bash /home/wly/projects/alpasim_ros2_ws/scripts/run_gt_dataset_streaming_static_occupancy.sh \
  1 3 \
  --alpasim-root /home/wly/projects/alpasim \
  --output-root /media/wly/Data/data_NuRec_v2
```

`1 3` 仍然是综合列表里的包含两端的场景序号范围。可追加：

```text
--candidate-manifest /absolute/static_occupancy_scene_candidates.csv
--driver-address 172.18.0.1:6789
--download-timeout-s 180
--recorder-timeout-s 120
--n-sim-steps 200
--work-root /tmp
--report /absolute/capture_report.csv
```

只有临时 USDZ / Wizard 工作目录在本次场景结束后清理；原始 clip、来源身份、scene_index.csv 和批量结果 CSV 会保留。HF 下载缓存也显式放进本次临时缓存，不通过导出 HF_HOME 改路径。

`--dry-run` 仅列出选中的场景和已有完成记录，不下载、不仿真，也不要求 recorder 已启动，可在正式运行前检查范围。

## 小规模确认后采集全部

先检查每个完成的 clip 有 `scene_identity.json`，`scene_verified=true`，且 metadata、validation、map 的 scene_id 一致。也可以运行索引检查：

```bash
python3 /home/wly/projects/alpasim_ros2_ws/scripts/capture_scene_index.py \
  --dataset-root /media/wly/Data/data_NuRec_v2
```

通过后继续：

```bash
bash /home/wly/projects/alpasim_ros2_ws/scripts/run_gt_dataset_streaming_static_occupancy.sh \
  1 999999999 \
  --alpasim-root /home/wly/projects/alpasim \
  --output-root /media/wly/Data/data_NuRec_v2
```

上面的结束序号表示覆盖列表中的所有场景。已经完成并验证的场景会显示 `SKIP`，包括前三个试采场景；不会重复下载或新增一个 clip。失败的 `.tmp` 目录不算完成，保留用于排查，后续成功重试会分配新的空闲编号。

成功现在同时要求 **仿真正常退出＋recorder 对同一次采集保存并验证完成的 clip**。单纯 Wizard 返回 0 不再等同于采集成功。默认报告是数据根目录下的 `reports/static_occupancy_streaming_report_v2.csv`，包含 scene_id、所选 artifact UUID、release、保存的 clip_id、状态和失败原因。未下载成功或录制失败会使本批返回非零，报告仍会保留。

中断时先停止 batch，再停止 recorder；Ctrl+C / SIGTERM 会关闭本批拥有的子进程并关闭当前来源上下文。recorder 中断时未完成的 clip 留在 `.tmp`，不作为完整样本接受。重启 recorder 后再重新运行需要的范围即可恢复。

## 重新自动标注并导出划分对应关系

采集完成后，用新的数据根运行你现有的标注流程。建议也使用新的 outcome 目录，不与旧批产物混合：

```bash
cd /home/wly/projects/alpamayo_like_dataset/dataset_tools
python3 run_pipeline.py \
  --dataset-root /media/wly/Data/data_NuRec_v2 \
  --outcome-root /media/wly/Data/outcome_full_v2 \
  --force
```

本补丁不修改标注步骤、样本筛选、模型标签或训练代码。新原始目录格式已做现有 Step2 reader 兼容测试。目录编号仍满足旧工具的 `test_clip_数字` 规则。

等 Step11/12 生成 split 后：

```bash
python3 /home/wly/projects/alpasim_ros2_ws/scripts/capture_scene_index.py \
  --dataset-root /media/wly/Data/data_NuRec_v2 \
  --split-manifest /media/wly/Data/outcome_full_v2/manifests/dataset_split_v0.1.jsonl \
  --test-scene-count 10 \
  --seed 42
```

输出到 `/media/wly/Data/data_NuRec_v2/reports/scene_splits`：

| 文件 | 内容 |
| --- | --- |
| `scene_split_index.csv` | clip_id ↔ scene_id ↔ artifact_uuid ↔ release ↔ split，以及样本数 |
| `train_scene_ids.txt` | 所有 train 场景 ID |
| `validation_scene_ids.txt` | 所有 validation 场景 ID |
| `test_scene_ids.txt` | 所有 test 场景 ID |
| `fixed_test_scenes.json` | 固定抽取至多10个 test 场景，保留资源版本、录制编号与来源 |
| `fixed_test_scene_ids.txt` | 上述小测试集的纯 scene ID 列表 |
| `scene_index_summary.json` | 场景数、划分数与小测试集规模 |

没有通过标注筛选、没有任何训练锚点的 raw clip 会标为 excluded。导出器会检查跨划分重复、重复锚点、找不到的 clip，以及锚点是否落在对应新录制时间范围内；不能把旧批 split 直接当作新批产物。

固定小测试集以导出的文件为准。相同输入、seed 和数量会生成同一选择；已有选择发生变化时默认拒绝覆盖，只有显式 `--force` 才替换。若 test 场景不足10个，输出全部可用 test 场景，并明确记录实际数量。

当前每个逻辑场景只允许一个完成 clip，所以现有 Step11 的 clip 分组等价于 scene 分组。将来若改成同一 scene 多次采集或多个片段，需要同步升级为按原始 scene 分组，不能跨 train/validation/test。

这次新划分能约束基于新数据的后续训练；它不能自动证明当前旧 checkpoint 从未见过其中场景。旧模型的训练场景归属仍要独立核对，报告中应记录这一点。

## 校验与限制

开发回归 **31 passed、0 failed、0 skipped（1.172秒）**，覆盖真实 OpenCV JPEG 写盘、录制起止、ID落盘与索引、上一场景地图拒绝/重试、异步地图与结束回调并发、重复场景、断点恢复、下载回退、无录制不能报成功、显式路径与目录空格、真实 Hydra 配置组合、现有标注reader兼容、划分映射与固定集合，以及子进程超时清理。

ROS消息、节点和服务外壳为测试替身；开发环境没有用户的完整 ROS2 / Docker / GPU 仿真。HF下载在测试中替换为本地小 USDZ，未重新下载全量 NVIDIA 数据。因此首次全量运行前，先完成上面的1–3场景本机试采。

## 改动文件

- `src/alpasim_dataset_tools/alpasim_dataset_tools/data_batch_recorder.py`
- `src/alpasim_dataset_tools/alpasim_dataset_tools/capture_identity.py`（新增）
- `src/alpasim_dataset_tools/config/data_batch_recorder.yaml`
- `scripts/run_gt_dataset_streaming_static_occupancy.sh`
- `scripts/run_gt_dataset_streaming_static_occupancy.py`（新增）
- `scripts/prepare_static_occupancy_candidate.py`
- `scripts/generate_static_occupancy_scene_candidates.py`
- `scripts/capture_scene_index.py`（新增）
- 本说明、验证记录和 `tests/scene_capture/`。
