# 0.2.1 小批量版本迁移依据

基线是实际小批量目录的 43 文件清单、`REPRODUCE.md`、`snapshot.py` 和冻结配置。早期工程只用于在临时树重建差异。按 [逐项映射](source-map.csv) 复核哈希和可执行位。原生源码、版本锁、研究协议、权重及数据各有独立来源，官方代码遵循 [上游许可](../manifests/LICENSE-AlpaSim.txt)。本仓库保留研究代码、协议和补丁，不分发模型、镜像或场景。

| 核查项 | SHA-256 |
|---|---|
| 43 文件源清单 | `33628783212fcc70df7eeaa84dca46966a46085ec7c1b34a00f029f94b52a64d` |
| 原小批量差异补丁 | `c8914d9a6a91a89f63db781fade99296c7f347b522180bb692858b9933ee967e` |
| 原冻结清单 | `dd1aef20c63076a1e27d9c1c4a6d3675a87ad89c9c7dccfaf9435506f6d2860d` |
| 实际被动采集 `a_pilot/capture.py` | `5ef12235694270c057b357f9fe97870563dcc047694407151d7f03b5cbd82de2` |
| 实际 `native-hooks.patch` | `5daec67fdf92d619ea2bbc57ca1a7d229ce5dcddde2a7f15beea7205c4a07e88` |
| 原阈值与窗口 `protocol.json` | `9012f3a40f6143407c58fa6b253d04fb7dbcf1b29327a1e5f475a8247d51f148` |
| 场景无关的六份有效配置 | `3e21b87d5595074ba43e83e75fa973e4cf4fbfedfec8d590ae2f4aaadfa46ed2` |

## 保持项与迁移差异

| 范围 | 实现与复核 |
|---|---|
| 原生调用 | `native_run.overlay` 只在每个尝试的私有树中复制固定的 driver 和 runtime 各三文件。`patch --fuzz=0`，逐文件核对补丁前后摘要，再只读绑定并检查实际挂载。旧插桩未改 |
| 预设和判等 | `native_run.wizard_args` 由固定预设生成单场景、单 rollout，保留 199 步上限、2.2 s 预热、20 步 MPC、六路标定、V5、记录交通和完整视频。`verify_config` 单独验证场景、资产链接、车型与纹理，再将场景相关字段和模型引用规范化，核对上表摘要。S2 的 controller、eval、ego_mask_overrides、generated-user-config-0、trafficsim 解析后相等，driver 仅改变 checkpoint 的定位方式 |
| 模型与镜像 | SDK 从原 HF 仓库引用改为容器内的固定快照目录，保留权重、SDK 提交、BF16、原生排序、采样设置与时钟策略。只读绑定 hub 和采集包，排除缓存根目录中的登录文件和本地配置。六服务保持镜像、命令和入口。Compose 禁构建和自动拉取，项目网络由 Docker 分配。Prometheus 和嵌套 Hydra 的输出定向到本次尝试 |
| 硬件 | `experiment.model_protocol` 独立处理设备字段。实际 CUDA 类型、设备名称、UUID、驱动、软件、镜像和耗时分别核验留证。四个请求 GPU 的容器限同一设备，保留 21,000 MiB 门槛。采样间隔内的独占性未知 |
| 随机性 | 默认会话请求值 0，保留原生自然采样和 `force_determinism=false`。记录实收种子、每次 SDK 调用前实际 CPU/CUDA 状态。`batch_results.repeat` 和 `run.py pair --strict` 对照独立会话。S2/R1 的请求与实收种子均为 413211，首步输入一致，首步有序候选不同 |
| 资产和地图 | `assets.catalog/validate` 使用固定提交、UUID、HF 路径、真实版本、LFS 大小与 SHA、CRC 及内部身份。两版分别验收。`scene_checks.recover` 复原可见性与掩码，`geometry_support` 和 `review_pet` 仅作离线诊断。空图层、入场速度缺失、删失和无机会分别披露。未来真值不进入驾驶调用 |
| 采集和评价 | `evaluate.official` 重做固定版原生聚合，与原件和独立逐帧窗核对。`scene_checks.audit` 和 `verify_tables.verify` 检查时钟、候选、控制、随机状态、数据完整性、事件及覆盖。持续接触、TTC 分段、ADE/FDE 共窗和掩码沿用已验收口径。原生计分窗和完整执行窗分别报告 |
| 正式统计 | `experiment.frozen` 用本次源文件指纹和原始清单重建正式清单。套表共用同一个已验收记录，交集复用须另行确认。`serial.publish/scan/aggregate` 用全局键和独立尝试登记，先复读再发布，保留驾驶失败。开发与正式目录分离。家庭实测数据一律不计入正式指标 |

完整参数见 [协议](protocol.md) 和 [原始参考锁](../config/reference.lock.json)。版本锁的 `HOME_REFERENCE_ONLY` 仅表示参考依据，学校是否通过由真实健康检查和独立试跑判定。
