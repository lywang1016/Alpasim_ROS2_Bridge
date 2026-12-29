# B、D 共用的目标框恒速度外推

## 输入假设

当前和历史 BEV 为**带跟踪 ID 的实例框**。使用仿真已给出的非自车中心、四元数、长宽高和类别。需要时可以逐帧从当时的 rig 局部坐标还原到世界系。仿真跟踪和范围是理想化输入。纯二值图像没有 ID 与轮廓对应关系，需先建立跟踪才能使用这个实现。

[cv.py](cv.py) 是预测算法。每个会话维护一个最多 21 帧的队列，步长为整数 100,000 微秒。同一 ID 同一类别从当前时刻向前取连续部分。世界平面速度等于该段首尾位移除以时间，逐帧预测中心，保持当前高度、朝向、尺寸和类别。只有一帧的对象保持原位。目标离开当前观测后立即移除，重新出现时不跨断点估速。保留图外已观测的对象，按各个预测帧的完整轮廓裁剪。每次决策独立重算未来。没有对转弯、加速、减速、坡度或未来新目标的专门预测。

输入几何单位为米，姿态为局部到世界的 xyzw 四元数。类型按 C02 使用 0 机动车、1 行人、2 骑行者、3 静态障碍物、4 其他。不能将没有收到一帧伪装成一帧空观测。禁止给模型提供轨迹对象、未来采样函数、未来目标名单、生命周期或未来自车位姿。整场元数据只能用来查已经出现的 ID 的长宽高和类别。

## 规划端

[planner.py](planner.py) 提供计划选择接口。各会话用 C02 的 Scope 和 Clock 初始化，时间边界使用共同终点。地图和标定与 C 组相同。下面的变量取自当前会话，代码展示接口顺序。

```python
from step_B.cv_b01 import Frame, Box
from step_B.cv_b01.planner import Planner
from step_C.online_c02.world import RearAxle

planner = Planner.from_map(scope, clock, edge=edge, split=split, lane=lane,
                           extent=extent, vehicle_size=ego_lwh, rig_to_box=offset_pose7)
# 逐个输入预热帧，之后每个实测时刻只输入一次。用原生车辆的当前真实后轴位姿。
for t, ego_pose7, measured in observations:
    rig = RearAxle(scope, t, ego_pose7)
    boxes = [Box(key, pose7, lwh, channel) for key, pose7, lwh, channel in measured]
    planner.observe(Frame(scope, t, boxes))
    # 若输入为每帧 rig 局部框，把上一行换成 planner.observe(Frame.from_rig(rig, boxes))。
    if t < clock.first:
        continue
    xyz, rot, edge_id, speed, steer, accel, route = get_current_sdk_inputs(t)
    result = planner.choose(rig, xyz, rot, edge_id, speed, steer, accel, route)
    record(result.winner, result.scores, result.forecast)
    if not result.forecast.issue_control:
        break
```

每次调用只建一份 Snapshot。世界坐标形状为 [64, 目标数, 7]，时间为当前时刻之后第 1 至第 64 个点。原有 C01Adapter 转换到同一当前后轴系并计算原始净距与掩码。无需写出 64 张全分辨率图。路缘代理保持静态，原始障碍和道路净距在 S v1 中各判一次 0.5 m 安全层。已知几何的六条候选即使全部有风险，也用原有规则取其中最高分。未知几何报错并保留原因。接口返回零基原始候选编号，不调用控制器。不启动 C 的 Online、NativeReplay 或 RecordedWorld。

## 在项目仓库验证 A01R

```bash
cd "$(git rev-parse --show-toplevel)"
bash step_B/cv_b01/run_a01r.sh "${BASE:?archive root}/B01_$(date +%Y%m%d_%H%M%S)"
```

[run_a01r.sh](run_a01r.sh) 默认采用家中工作站的原生解释器和旧实验目录，支持通过 N、PY、W、F 和 U 指向已有副本。它只启动 CPU 进程，先在新目录编译原有 span.cpp、运行测试，再执行下面两个阶段。

1. [predict_local.py](predict_local.py) 用 [a01r_io.py](a01r_io.py) 顺序读 ASL 的 actor_poses。C01 缓存只读取静态地图、标定、原有计划、当前状态和路线等白名单字段。按决策索引传入当步输入。保留真实预热，起始缺少历史时报告实际长度。已经开始后的缺帧会中止。写入 forecast/decisions.csv 与逐步 npz，最后生成 sealed.json。
2. [assess_local.py](assess_local.py) 独立进程先核对封存范围、文件摘要和 C01 锁，再载入真值。逐步核对当前目标、可还原的历史速度、投影、道路净距、B/C 重算得分与选择。原始交通与固定六候选在同一时间轴配对。结果写入 assessment。

| 文件 | 统计口径 |
|---|---|
| forecast/decisions.csv | 每节点的原选、B 选择、历史覆盖、单帧目标数、风险、终点标志和内层查询评分耗时，耗时不含读取文件和模型推理 |
| forecast/prefix_checks.csv | 每场首、中、末各自重建会话，只传入截至该时刻的观测与候选，逐元素核对外推、净距、S、Q 和原始候选编号 |
| assessment/horizons.csv | 0.1、1、2、3、4、5、6.4 s 的同 ID 中心误差、单侧出现次数、原始占据交并比、精确率与召回率。像素统计是时刻内所有目标二维并集，跨节点累计，不含道路与膨胀。单独列出按层高过滤后的六候选安全层触碰 TP、FP、FN |
| assessment/candidates.csv | 每候选 B/C 分数、首次触及障碍安全层的帧号、最小净距和任意时刻触碰的误报漏报。首次帧号 0 表示未触碰 |
| assessment/paired.csv | 每节点按原选、B 选择和 C 选择，统一查记录未来下的障碍安全层、原始栅格和路缘代理。ref_raw 对应原始栅格重叠 |
| assessment/summary.csv | 分会话的节点计数与 FIRST5 合计。R1 单列。包含末节点诊断，以 nonterminal 单列可执行节点 |

空分母记 NA。所有离线触碰均为计划与栅格的几何事件，不能解释为已经驾驶发生的碰撞。评估累计计数时，重叠窗口不独立。没有用结果挑选外推参数。

## 数据与文献

a01r 子目录仅为已有六个历史会话服务。由 C02 回传的 clocks.csv、tracks.csv、choices.csv 按白名单抽取。只保留会话时钟、静态 ID 到类别和尺寸的映射及 A 原选编号。R1 与 S2 共用相同资产和静态规格，历史各自建立。替换场景时不能硬套这些索引。

- [Dauner et al., CoRL 2023](https://proceedings.mlr.press/v229/dauner23a/dauner23a.pdf#page=5) 在 PDM-Closed 中使用恒速度外推周边交通。
- [Chang et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Chang_Argoverse_3D_Tracking_and_Forecasting_With_Rich_Maps_CVPR_2019_paper.pdf#page=7) 用观测段平均速度构建 Argoverse 的恒速度预测基线。
