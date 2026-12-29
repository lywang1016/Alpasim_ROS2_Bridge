# A 组 · 原生 Alpamayo2-Edge 闭环基线

## AE01 正式入口

官方 Edge 原生 CLOSEST_LATERAL 选择，原生 MPC 发控。隔离挂接仅采集与执行统一截止。旧 P1 计划和 HOME_REFERENCE_ONLY 保留用于历史复现。

从[仓库根目录](../README.md)使用 `bash experiments/setup_school.sh` 完成一次初始化。以下命令依次为计划、两版开发小样和该组正式 441 场，按需单独选择。正式结果为 `A_441_Return.zip`。版本、续跑与核验见[部署说明](../experiments/README.md)。

```bash
bash experiments/run_full.sh A --dry-run
bash experiments/run_full.sh A --smoke
bash experiments/run_full.sh A
```

---

## 历史开发与复现记录

以下为当时的版本、结论和开发命令。学校正式运行以上述 AE01 入口为准。

正式实验统一在学校 Blackwell 6000 服务器上进行。**目前已完成家庭离线验收。学校先验收机器和两版开发样本，收到正式指令后再启动 P1。** 这里使用独立官方 AlpaSim，运行 A 无需 ROS 2、家庭采集目录、旧 runs 或回传压缩包。

| 位置 | 职责 |
|---|---|
| 本仓库 `step_A` | 已验收的 0.2.1 小批量采集与评价、统一入口、临时插桩、回归测试、冻结清单 |
| 独立官方仓库 N | 固定 `0fceec9ebc917a7f910811b677739ddebbabba51`，提供 Wizard、仿真服务源码、原生评价、导航和车头、Python 环境 |
| [协议](docs/protocol.md) · [版本锁](config/reference.lock.json) · [迁移说明](docs/migration.md) · [源码映射](docs/source-map.csv) | 固定模型、两版资产、参考摘要、评价窗、失败处理和复现边界 |
| 本机持久卷 | 两个现有的独立目录，分别存放共享 USDZ 和完整尝试。运行数据、镜像、权重、路径、凭据都放在 Git 外 |

## 1. 拉取研究代码

首次克隆使用有仓库读取权限的 SSH 账号。`GIT_LFS_SKIP_SMUDGE` 只作用于本次 Bridge 检出，A 的必需 LFS 内容在独立官方仓库中。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch main --single-branch git@github.com:lywang1016/Alpasim_ROS2_Bridge.git
cd Alpasim_ROS2_Bridge
git rev-parse HEAD
python3 -B step_A/run.py selftest
```

已有 checkout 先查看 `git status --short --branch`、`git branch -vv` 和 `git remote get-url origin`。确认工作区干净、当前分支为跟踪本仓库 `origin/main` 的 `main`，再执行下列命令。存在本地修改或分歧时保留原目录，另行克隆核查。实验中途不要更新任一仓库。

```bash
git pull --ff-only origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
python3 -B step_A/run.py --help
```

核对本地 SHA、远端 SHA 和本次交付 SHA。日常同步后先做自检和只读检查。协议或实现指纹改变时保留旧提交及原结果，在新指纹下重新验收。

## 2. 设置本机

以下命令用 Bash，在 Bridge 根目录执行。需要 Linux x86_64、Python 3.11+ 入口、Git 和 Git LFS、GNU patch、uv、Rust/Cargo、可用的 NVIDIA 驱动与 Container Toolkit、Docker Engine 和 Compose V2 命令接口。原生环境锁定 Python 3.12.14。使用有 Docker 和数据卷访问权的普通账号。确认本机可以使用 [模型](https://huggingface.co/nvidia/Alpamayo2-Edge)、[NuRec 数据集](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) 和镜像。凭据在各工具的本机凭据存储中配置。

```bash
CLI=(python3 -B step_A/run.py)
CFG="$PWD/step_A/config/school.local.toml"
unset CUDA_VISIBLE_DEVICES UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.free --format=csv
docker compose version
git lfs version
uv --version
findmnt -o TARGET,SOURCE,FSTYPE
test -e "$CFG" || cp step_A/config/school.example.toml "$CFG"
"${EDITOR:-vi}" "$CFG"
```

编辑 [配置样例](config/school.example.toml) 的本机副本。路径填无空格、无软链接的绝对路径。N 可取 Bridge 旁的 `alpasim_official_edge`，首次克隆只需父目录存在。`hf_home` 是专用缓存根目录，下面为 `hub/`。GPU 选择一张卡，优先填完整 UUID，也接受字符串形式的索引。不要依赖系统默认 GPU。

- `mount` 是实际持久挂载点，`source` 对应 `/proc/self/mountinfo` 分隔符之后的来源字段。先从 `findmnt` 和管理员处核对。NAS 或服务器专用盘任选其一。拒绝根分区、临时卷、挂载身份不符和嵌套目录。
- 确认挂载后在卷上准备独立、可写的 `usdz` 和 `archive`，保留原有内容。需支持独占锁、软链接、原子改名、同步、重开和 Docker 的主机路径绑定。只有挂载检查通过才允许写入。
- `quota="user"` 使用 Linux `quota -w -p -v` 的当前用户块限额，与可用空间取小。仅在管理员确认 `statvfs.f_bavail` 已代表实际可用额度或无限额时选 `quota="statvfs"`。独立的 NAS、项目或组织限额须另行核实。不能确认时暂停。按两次实测和全阶段需求调整 `min_free_gib`，样例的 32 GiB 只是停止阈值。不能据此推定 441 次空间足够。

在每个新终端恢复 `CLI` 和 `CFG`，再从本机配置取路径，避免两套路径值。

```bash
CLI=(python3 -B step_A/run.py)
CFG="$PWD/step_A/config/school.local.toml"
readarray -t loc < <(python3 - "$CFG" <<'PY'
import sys, tomllib
with open(sys.argv[1],"rb") as f:
    cfg=tomllib.load(f)
for group,name in [("host","native"),("host","hf_home"),("storage","archive"),("storage","usdz")]:
    print(cfg[group][name])
PY
)
N="${loc[0]}"
export HF_HOME="${loc[1]}"
ARCH="${loc[2]}"
USDZ="${loc[3]}"
findmnt -T "$ARCH" -o TARGET,SOURCE,FSTYPE
df -h "$ARCH" "$USDZ"
python3 -B step_A/tools/check_storage.py --config "$CFG"
```

## 3. 首次准备依赖

在干净终端操作，退出其他 Python 环境。以下准备命令需要明确选项，不会启动仿真。官方仓库缺失时用 `--clone` 固定检出，已存在时只核查其提交和工作树。版本不同或有修改时选择新的目录，避免覆盖。已有完整依赖只需跳到第 4 节。

```bash
if [ ! -e "$N" ]; then
  "${CLI[@]}" bootstrap --config "$CFG" --clone
else
  python3 -B step_A/tools/check_inputs.py --native "$N"
fi
"${CLI[@]}" bootstrap --config "$CFG" --lfs
"${CLI[@]}" bootstrap --config "$CFG" --env
"$N/.venv/bin/hf" auth login
"${CLI[@]}" bootstrap --config "$CFG" --model
```

`--lfs` 仅补固定版 V5、车头和变换所需对象。`--env` 在 N 中按 `uv.lock` 执行 `uv sync --locked`，带 `all` 和 `transfuser`，编译 gRPC、构建本地 `utils_rs`，执行官方 Transformers 兼容补丁，复核锁定包、SDK VCS 提交及源码摘要。只在首次初始化的专用环境中执行。`--model` 下载固定快照 `b92b6aa326bd3e2235db28f248ad5a30b5890e64`，核对全部 12 个文件和软链接。不要把令牌写进命令或配置。

### 镜像准备

家庭基准 `alpasim-base:0.212.0` 是本地构建，尚无已核实的在线仓库地址。优先通过获准的家校离线渠道传输原始镜像。下列导出命令在持有两份正确镜像的机器上执行，目标为仓库外有足够空间的现有目录。两端均检查标签冲突，避免覆盖机器上需要保留的同名镜像。

```bash
BASE=alpasim-base:0.212.0
RENDER=nvcr.io/nvidia/nre/nurec-ga:26.10.00
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$BASE" "$RENDER"
docker image save -o "$HOME/A-images.tar" "$BASE" "$RENDER"
(cd "$HOME" && sha256sum A-images.tar > A-images.tar.sha256)
```

学校收到文件后从可信渠道独立比对校验值，再导入。下例假设两个文件都在学校用户的主目录。

```bash
(cd "$HOME" && sha256sum --check A-images.tar.sha256)
"${CLI[@]}" bootstrap --config "$CFG" --load-images "$HOME/A-images.tar" \
  --sha256 "$(cut -d' ' -f1 "$HOME/A-images.tar.sha256")"
```

原始本地 image ID 以版本锁的 `home_common.images` 为准。渲染器的仓库清单已单独查询，固定为 `nvcr.io/nvidia/nre/nurec-ga@sha256:cec2374b07e7f48d08cb7dafd7ec296a0b3dafabc46aa8e96b1564842021776d`。离线导入可能没有 RepoDigests，要核实归档来源、SHA 和导入后 ID。仅在需要在线准备渲染器且本地已有正确 base 时使用下列选项。

```bash
docker login nvcr.io
"${CLI[@]}" bootstrap --config "$CFG" --pull-renderer
```

## 4. 到货验收

先检查版本和权限。默认 `doctor` 只读，输出 `OK`、`未测`、`BLOCK`。随后显式执行两个目录的试写和容器检查。`--probe` 分别写入 1 MiB 随机探针、fsync、改名、重开校验，只移除探针本身。`--container-test` 使用现有镜像、禁网、禁止拉取，核对内外 UUID、Torch/CUDA 及原生 BF16 运算。仅在服务器验收时运行容器检查。

```bash
"${CLI[@]}" doctor --config "$CFG"
"${CLI[@]}" doctor --config "$CFG" --probe --container-test
PYTHONPATH="$PWD/step_A" "$N/.venv/bin/python" -B -m unittest discover -v -s step_A/tests
```

选择的 GPU 无其他计算进程且至少空闲 21,000 MiB 时才能启动。保留完整 BF16、六相机、22 张输入、K=6、未来 64 点、10 Hz、原生控制、全部日志和原始数据。逐次核对镜像、设备请求、只读挂载、实际加载模型和阶段时钟。每个进程只运行一个 rollout。遇到镜像栈不支持新卡时，保存运行环境与错误，单列软件差异、重新离线回归和两次验收，不自动改精度、帧率、模型或依赖。

### 两个独立开发样本

两条预览不访问资产。正式执行必须逐条人工确认，顺序为 26.01、26.04。两者均排除在两套正式清单外。

```bash
S01=clipgt-1d205d02-7180-40c0-8242-22e57ad977d7
S04=clipgt-00040136-e651-4abd-991d-0655ccda9430
"${CLI[@]}" smoke --scene "$S01" --dry-run
"${CLI[@]}" smoke --scene "$S04" --dry-run
```

准备第一场。`--fetch` 允许请求固定提交的 LFS 元数据和缺失文件。已有同 UUID 文件会深验 SHA-256、大小、ZIP CRC、片段、版本和内部结构，失配时停止并保留原件。新下载先入独立部分目录。缓存证明留在 `usdz/.verified`。首次核实需联网或从可信渠道一并移入已核验的缓存和证明。常规启动不会自行下载。`configure` 只生成配置并检查 Compose，使用 `wizard.run_method=NONE`，需要可见的本机 GPU 和可用的本地端口。

```bash
"${CLI[@]}" asset --config "$CFG" --scene "$S01" --fetch
"${CLI[@]}" configure --config "$CFG" --scene "$S01" --out "$ARCH/config-2601"
"${CLI[@]}" smoke --config "$CFG" --scene "$S01" --execute
"${CLI[@]}" smoke --config "$CFG" --scene "$S01" --dry-run
```

确认 `verified=true`、`qc/gate.json`、`evaluation.json`、`tables/resources.csv` 和 `complete.json`。复核 ASL、Parquet、原始结果、全部逐步 JSONL/NPZ、图像和标定引用、候选顺序、选择、控制、RNG、缺测标记、U、计分时间窗、事件、距离、时长、峰值显存和读回。通过后再准备第二场。

**两个开发样本和正式任务均按技术质量验收。** `complete.json` 的 `verified` 表示技术完成。驾驶表现看 `evaluation.json` 和正式报告 `records` 中的 `native_status`、`passed`、`failure_reason`、`score` 与 `recomputed_U`。驾驶失败、碰撞、越界和合法零分全部保留并参与对应统计。单独查看 `tables/runs.csv` 时，`full_events` 是完整执行窗的事件，官方结论以计分窗为准。判断规则见[技术验收与驾驶表现](docs/protocol.md#技术验收与驾驶表现)。

```bash
"${CLI[@]}" asset --config "$CFG" --scene "$S04" --fetch
"${CLI[@]}" configure --config "$CFG" --scene "$S04" --out "$ARCH/config-2604"
"${CLI[@]}" smoke --config "$CFG" --scene "$S04" --execute
"${CLI[@]}" smoke --config "$CFG" --scene "$S04" --dry-run
```

26.04 另查原生渲染、遮罩和车头对齐、地图、路由和 V5、目标进出及速度缺测。看原生视频并核对 `qc/recovery.json`、`qc/visibility.npz`、`tables/coverage.csv` 和 `geometry/`。仅能读取地图或生成配置不足以确认兼容性。技术失败停止，同一个命令在修复后创建独立尝试。保留所有历史失败和真实驾驶失败。

## 5. 正式计划与续跑

`plan` 可随时离线预览。两次验收通过后把清单写到已核实的持久卷，记录两个 Git SHA、协议与软件指纹和清单 SHA。文件只允许新建。P1 必须为 441 个不同场景，各一次，26.01 有 177 个，26.04 有 264 个。共享草案不可直接执行。

```bash
"${CLI[@]}" plan --through P6
PLAN="$ARCH/A-P1-v1.json"
"${CLI[@]}" plan --through P1 --freeze "$PLAN"
"${CLI[@]}" run --config "$CFG" --plan "$PLAN" --phase P1 --dry-run
```

**仅在收到正式 P1 指令后单独执行下一条命令。** 两个同协议、同软件环境的开发验收记录必须先通过读回。若所有资产已准备好，可去掉 `--fetch`。

```bash
"${CLI[@]}" run --config "$CFG" --plan "$PLAN" --phase P1 --fetch --execute
```

另一个终端设置相同的路径变量后，用 `touch "$ARCH/.pause-A"` 请求在当前任务完成后暂停。确认挂载正常、原进程已退出且没有遗留容器。核实标记属于本轮后移走，先看续跑预览，确认后再执行恢复。

```bash
test ! -f "$ARCH/.pause-A" || mv "$ARCH/.pause-A" "$ARCH/pause-$(date +%s)"
"${CLI[@]}" resume --config "$CFG" --plan "$PLAN" --phase P1 --dry-run
"${CLI[@]}" resume --config "$CFG" --plan "$PLAN" --phase P1 --fetch --execute
"${CLI[@]}" report --config "$CFG" --plan "$PLAN" --phase P1 --out "$ARCH/P1-report-$(date +%s).json"
```

`archive/{smoke,formal}/协议指纹/全局键/attempt-*` 保存每次尝试。`attempt.json` 记录替代关系，`health.json` 记录环境，`failure.json` 标注技术阶段。未登记或中断的目录保留。`manifest.json` 列出文件大小、SHA 和链接，重开读回成功才发布 `complete.json`。恢复和统计会重新读原件及共享场景，大数据卷需要时间。已登记文件损坏、重复登记、混用协议或挂载变化都会阻断，须核对备份和现场。不得删除低分、碰撞、偏离或接管失败的有效记录来重新抽样。

中断后先用 `resume --dry-run` 查看 `verified` 和 `attempt_issues`，用 `report` 输出文件核对 `pending_keys` 和 `records`。有有效完成回执的键会跳过，历史失败仍列出。仅有临时回执或技术失败的尝试不计入有效结果。先解决挂载、启动、数据或评分异常，再为未完成键启动独立尝试。若已登记结果复读报错，先停机核查，禁止手工补写回执。

后续阶段只在交集 173 个片段的协议、资产、起点和原始记录复用审核通过后，增量冻结新清单，例如 `"${CLI[@]}" plan --through P4 --freeze "$ARCH/A-P4-v1.json" --ack-reuse`。后续实际启动也需 `--ack-reuse`，每次只指定一个阶段。前序未完成会阻断。两表分别汇总，不合并成一个总分。441 先场景内再场景间等权。875 每轮按官方窗里程和有责或越界的场景数计算，零事件保留总量并记 NA。三轮完整且均有限才计算均值和样本标准差。详见[协议](docs/protocol.md)。

## 6. 独立重评和排错

用 `ATTEMPT` 行输出的完整目录作为 `JOB`。重评结果输出至全新目录，不改原件或登记状态。独立会话严格配对是可选检查，`LEFT` 和 `RIGHT` 应指向同一场景各自的完整尝试。

```bash
read -r -p '原始 attempt 绝对路径 ' JOB
"${CLI[@]}" evaluate --config "$CFG" --job "$JOB" --out "$ARCH/review-$(date +%s)"
read -r -p '独立会话一 ' LEFT
read -r -p '独立会话二 ' RIGHT
"${CLI[@]}" pair --config "$CFG" --left "$LEFT" --right "$RIGHT" --strict --out "$ARCH/pair-$(date +%s).json"
```

配对检查先保存输入、CPU/CUDA 随机状态、首步及逐步有序 K、选择、控制和轨迹差异，再按严格模式返回退出码。自然采样默认按场景与重复号配对，不宣称共享噪声。历史六次仅用于离线验证。

| 现象 | 处理 |
|---|---|
| 原生、SDK、LFS、模型不匹配 | 用 `python3 -B step_A/tools/check_inputs.py --native "$N" --nav` 核对，检查 `git -C "$N" status --short` 和模型内软链接。保留现状，使用独立干净目录 |
| 容器、GPU、显存或网络池报错 | 查 `docker info`、`docker network ls`、`nvidia-smi` 和该次 `launch.log`，检查默认地址池、端口及选中设备，不影响其他作业 |
| Wizard、资产、遮罩或地图失败 | 查 `setup/wizard.log`、`setup/verified.json`、`setup/compose-a.yaml`、`qc/checks.csv`。核对源提交和共享缓存，未确认的覆盖单列 |
| 掉盘、读回、配额错误 | 停止新任务，核实原挂载来源、额度和已保存原件，重新执行 `doctor --probe` 并预览。禁止向同名系统目录回填 |
| 指纹或清单不一致 | 取回原提交和原冻结文件，核实两次验收。不要直接改清单或收据 |

**家庭验证范围**　已实测源码检查、历史原件重评、只读设备和镜像核对、隔离的 S2 配置生成与 Compose 解析、两版预览、故障和续跑模拟。首次安装、镜像导入、实际下载、Blackwell 容器、学校持久卷、两版开发闭环和 P1 均待学校验收。

## 7. A01R 验收修订的离线回归

沿用 0.2.1 和原生版本锁。新增的验收模块依赖 Python 标准库及已有的独立复算函数。代码和协议说明参与实现指纹，旧提交及旧计划的读回方式见[协议](docs/protocol.md#恢复)。在学校部署已审查的干净版本，核对新指纹并按第 4 节重新验收两版开发场景，再按第 5 节使用新文件名冻结计划。

第 4 节的单元测试包含驾驶失败、技术故障、统计分母及中断恢复夹具。真实 A01R 回放需另行提供只读批次、原始缓存和独立的空白工作空间。在 Bridge 根目录设置 `N`、`BATCH`、`SCRATCH`，分别指向官方工程、包含 `raw/jobs.csv` 的批次和仓库外空目录。以下命令只重建历史结果，原始 USDZ 和各次输入会复制到暂存区，预留至少 25 GiB。所有测试链接均指向暂存区内部。

```bash
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
mkdir "$SCRATCH/old"
git archive 6220d802902bef2937bbeabe231c38a0bcde2b9e step_A | tar -x -C "$SCRATCH/old"
PYTHONPATH="$SCRATCH/old/step_A" "$N/.venv/bin/python" -B step_A/tests/replay_acceptance.py "$BATCH" "$SCRATCH/before" --baseline
PYTHONPATH="$PWD/step_A" "$N/.venv/bin/python" -B step_A/tests/replay_acceptance.py "$BATCH" "$SCRATCH/after" --native "$N"
```

分别检查两个目录的 `evidence.json`。回放沿用历史开发键，将统计范围限定在开发子集。调度试验替换了挂载检查和学校验收前置条件，禁止启动原生运行。临时结果不能并入正式清单。
