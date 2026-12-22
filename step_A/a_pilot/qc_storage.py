"""Measure a completed pilot using lstat. Separate archival directories from model/asset costs."""

import stat
from collections import defaultdict

from .common import require, table

FIELDS = (
    "files",
    "directories",
    "symlinks",
    "duplicate_inodes",
    "regular_bytes",
    "link_bytes",
    "directory_bytes",
    "logical_bytes",
    "allocated_bytes",
)
RUN = (
    "asl",
    "trace",
    "video",
    "native_metrics",
    "controller_csv",
    "native_other",
    "first_report",
    "launcher_other",
)


def category(p):
    top = p.parts[0]
    if top == "native":
        if p.suffix == ".asl":
            return "asl"
        if p.suffix == ".mp4":
            return "video"
        if p.suffix == ".parquet" or p.name in (
            "results-summary.json",
            "metrics_results.png",
            "metrics_results.txt",
        ):
            return "native_metrics"
        if p.suffix == ".csv" and "controller" in p.parts:
            return "controller_csv"
        return "native_other"
    return {"trace": "trace", "report": "first_report"}.get(top, "launcher_other")


def inventory(live, review, asset):
    require(live.is_dir() and review.is_dir() and asset.is_file(), "Missing storage input")
    seen = set()
    rows = defaultdict(lambda: dict.fromkeys(FIELDS, 0))
    for root, name in [(live, None), (review, "final_review"), (asset, "persistent_usdz")]:
        for path in [root, *sorted(root.rglob("*"))] if root.is_dir() else [root]:
            key = name or ("launcher_other" if path == root else category(path.relative_to(root)))
            z = rows[key]
            st = path.lstat()
            ino = (st.st_dev, st.st_ino)
            if ino in seen:
                z["duplicate_inodes"] += 1
                continue
            seen.add(ino)
            if stat.S_ISREG(st.st_mode):
                z["files"] += 1
                z["regular_bytes"] += st.st_size
            elif stat.S_ISLNK(st.st_mode):
                target = path.resolve(strict=True)
                require(
                    target == asset or target.is_relative_to(live), "Unexpected external symlink"
                )
                z["symlinks"] += 1
                z["link_bytes"] += st.st_size
            else:
                require(stat.S_ISDIR(st.st_mode), "Special file")
                z["directories"] += 1
                z["directory_bytes"] += st.st_size
            if not stat.S_ISDIR(st.st_mode):
                z["logical_bytes"] += st.st_size
            z["allocated_bytes"] += st.st_blocks * 512
    return rows


def report(live, review, asset, out):
    data = inventory(live, review, asset)
    parts = [*RUN, "final_review", "persistent_usdz"]
    require(set(data) == set(parts), "Missing storage class")
    items = []

    def add(name, group, kind, basis, notes, mult=1):
        counts = {k: mult * sum(data[x][k] for x in group) for k in FIELDS}
        items.append(
            dict(
                item=name,
                row_type=kind,
                basis=basis,
                **counts,
                allocated_GiB=round(counts["allocated_bytes"] / 2**30, 8),
                scope=notes,
            )
        )

    notes = [
        "单次闭环唯一原始记录",
        "原始 SDK、RNG、计时及证据",
        "一份视频及两个软链接自身",
        "三个 Parquet、官方汇总 JSON、TXT、PNG",
        "控制器逐步命令",
        "余下原生配置、日志、监控及目录项",
        "启动后的首份辅助报告",
        "启动日志、挂载副本、临时索引及其他目录项",
        "并列的最终复评目录",
        "独立数据盘缓存原件，多个引用只计一次",
    ]
    for part, note in zip(parts, notes, strict=True):
        add(part, [part], "asset" if part == "persistent_usdz" else "component", "实测", note)
    all_run = [*RUN, "final_review"]
    add(
        "native_subtotal",
        ["asl", "video", "native_metrics", "controller_csv", "native_other"],
        "subtotal",
        "实测",
        "已含在 live02，不再叠加",
    )
    add("live02_total", RUN, "subtotal", "实测", "包含首份报告及指向共享资产的软链接，不跟随")
    add("one_run_retained", all_run, "total", "实测", "live02 加并列复评，未计历史和本轮质检衍生品")
    add("one_run_plus_one_asset", parts, "total", "推导", "同一运行加一份 E4 大小的资产")
    for n in [100, 1000]:
        add(
            f"{n}_runs_cached",
            all_run,
            "projection",
            "推导",
            "已缓存场景，新增运行，保留两份报告",
            n,
        )
        add(
            f"{n}_runs_new_assets", parts, "projection", "推导", "每次一个新资产，均假设 E4 大小", n
        )
    table(out, items)
    return {v["item"]: {k: v[k] for k in ("logical_bytes", "allocated_bytes")} for v in items}
