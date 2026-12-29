"""Host-specific execution notes for the local return archive only."""

from pathlib import Path
import os


def write_run(root):
    keys = ("R", "N", "BASE", "W", "F", "BP", "CP", "ORIG", "U", "HF_HOME", "P", "T")
    env = ["export " + k + "=" + os.environ[k] for k in keys]
    env.append(
        "export ZIP="
        + str(
            Path(os.environ["K"]).with_suffix(".zip")
            if "ZIP" not in os.environ
            else os.environ["ZIP"]
        )
    )
    note = (
        """# 原机操作记录

仓库和原机数据位置如下。P 和 T 指向本次签收批次，重做时请使用 new 产生的全新目录。

```bash
"""
        + "\n".join(env)
        + """
```

运行环境由 step_E/score_de04/run.sh 给出。原机先验包和离线测试，再进行主机、容器和四个实帧的独立核验。span.so 为主机预检的提前编译项，随后由两棵独立运行树重编核对。主机读回适配器和打包工具在首轮运行过程中完善，在线容器代码以逐场封存的摘要为准。集成测试和结果导出均在容器外进行。下列命令从各自工作目录执行，按复现入口预设变量。

```bash
cd "$K"
sha256sum --quiet -c SHA256SUMS
"$PY" -B run.py test
for scope in s5 focus all; do
  "$PY" -B run.py local --raw "$ORIG" --cache "$F/cache" --scope "$scope" --out "$T/$scope"
done
cd "$R"
"$PY" -B "$Q/build.py" new
"$PY" -B -m step_C.online_c02.host_check
"$PY" -B -m step_E.online_de03.preflight
export PYTHONPATH="$T/host:$Q:$K/tools:$PYTHONPATH"
cd "$T"
"$PY" -B -m step_E.online_de03.bundle
"$PY" -B -u "$Q/history.py"
PYTHONPATH="$K/tests:$PYTHONPATH" "$PY" -B "$Q/test_de04.py"
"$PY" -B -u -m step_E.online_de03.batch --until D-S2
"$PY" -B -u -m step_E.online_de03.batch
```

独立终端在同一环境跟踪每个已封存且复核完成的会话。

```bash
"$PY" -B -u -m step_E.online_de03.score_batch --watch
"$PY" -B -u "$Q/export_runs.py" --watch
```

evidence/attempts 下的 JSON 保存批处理子进程参数、起止时间与返回码。evidence/runs 下保存原始文件清单和配置。evidence/container_D.json 对应 B/D 的仅历史世界，container_E.json 对应 C/E 的记录交通世界。两棵树分别限制导入和挂载。部署时以 DE04_GROUP 决定纯选或优化。新场景不允许读取离线 fixtures 或评价结果。

最终汇总后运行包内核查、SHA-256 和压缩完整性检查。任何单次闭环均可用已保留的目录和 run.sh audit 标签重算验收。该命令写入本次 reviews，验证副本时应在副本上运行。
"""
    )
    (root / "RUN.md").write_text(note)
