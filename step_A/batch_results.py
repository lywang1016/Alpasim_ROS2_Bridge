"""Build the small batch tables. Operational evidence stays in the run directories."""

import hashlib
import json
import stat
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from a_pilot.common import digest, readj, require, table
from a_pilot.qc_restore import read_csv
from a_pilot.telemetry import latency, records
from acceptance import FAILURES, scored_rollout

TTCKEYS = ("full", "before_first_contact", "outside_contact", "during_contact")


def resources(job, report, qc):
    counts = defaultdict(Counter)
    dirs = 0
    seen = set()
    for f in [job, *sorted(job.rglob("*"))]:
        s = f.lstat()
        key = (s.st_dev, s.st_ino)
        if key in seen:
            continue
        seen.add(key)
        rel = f.relative_to(job)
        if f == job:
            group = "other"
        elif rel.parts[0] == "trace":
            group = "trace"
        elif rel.parts[0] == report:
            group = "review"
        elif rel.parts[0] == qc:
            group = "qc"
        elif rel.parts[0] == "native" and f.suffix == ".asl":
            group = "asl"
        elif rel.parts[0] == "native" and f.suffix == ".mp4":
            group = "video"
        elif rel.parts[0] == "native" and (
            f.suffix == ".parquet"
            or f.name in ("metrics_results.txt", "metrics_results.png", "results-summary.json")
        ):
            group = "metrics"
        else:
            group = "other"
        if stat.S_ISDIR(s.st_mode):
            dirs += s.st_size
        else:
            counts[group]["logical"] += s.st_size
        counts[group]["allocated"] += s.st_blocks * 512
    result = {
        f"{group}_{kind}_bytes": counts[group][kind]
        for group in ("asl", "trace", "video", "metrics", "review", "qc", "other")
        for kind in ("logical", "allocated")
    }
    for kind, cmd in [("allocated", ["du", "-s", "-B1"]), ("logical", ["du", "-sb"])]:
        total = sum(c[kind] for c in counts.values())
        du = int(subprocess.check_output([*cmd, job], text=True).split()[0])
        require(
            du == total or (kind == "logical" and du == total + dirs),
            "Disk totals inconsistent",
        )
        result["run_" + kind + "_bytes"] = total
    return result


def diff_steps(x, y):
    x = list(x)
    y = list(y)
    n = min(len(x), len(y))
    different = [i for i, (a, b) in enumerate(zip(x, y)) if a != b]
    difference = len(different) + abs(len(x) - len(y))
    return {
        "equal": difference == 0,
        "compared": n,
        "unequal": difference,
        "first_step": different[0] if different else (n if difference else None),
    }


def array_hash(*arrays):
    h = hashlib.sha256()
    for item in arrays:
        h.update(np.ascontiguousarray(item).tobytes())
    return h.hexdigest()


def signature(job, review):
    raw = records(job / "trace", "inputs")
    arrays = defaultdict(list)
    with np.load(review / "aligned.npz", allow_pickle=False) as z:
        for t, idx in zip(z["origin_us"], z["a_idx"], strict=True):
            d = raw[int(t)]["hashes"]
            arrays["prepared_input"].append(tuple(sorted(d.items())))
            for key, value in d.items():
                arrays[key].append(value)
            with np.load(job / "trace" / f"sdk_{t}.npz", allow_pickle=False) as a:
                for k in ("cpu_rng", "cuda_rng"):
                    arrays[k].append(array_hash(a[k]))
                arrays["ordered_k"].append(array_hash(a["xyz"], a["rot"]))
                arrays["local_selection"].append(array_hash(a["xyz"][idx], a["rot"][idx]))
                arrays["previous_plan"].append(
                    array_hash(a["previous_xyz"], a["previous_q"]) if "previous_xyz" in a else None
                )
        arrays["clock_relative"] = list((z["origin_us"] - z["origin_us"][0]).tolist())
        arrays["selected_index"] = z["a_idx"].tolist()
        arrays["published_k"] = [r["set_hash"] for r in read_csv(review / "decisions.csv")]
        arrays["published_A"] = [r["a_hash"] for r in read_csv(review / "decisions.csv")]
        arrays["executed_box"] = [array_hash(x, q) for x, q in zip(z["box"], z["box_q"], strict=True)]
        arrays["controller"] = [
            (r["u_steering_angle"], r["u_longitudinal_actuation"])
            for r in read_csv(review / "controls.csv")
            if r["phase"] == "driven"
        ]
        path = z["box"][:, :2]
    return dict(arrays), path


def repeat(a, b):
    left, x = signature(a.job, a.review)
    right, y = signature(b.job, b.review)
    require(left.keys() == right.keys(), "Repeat features changed")
    n = min(len(x), len(y))
    delta = np.linalg.norm(x[:n] - y[:n], axis=1)
    diffs = {k: diff_steps(left[k], right[k]) for k in left}
    ids = [next((int(i) for i, d in enumerate(delta) if d > lim), None) for lim in (1e-6, 0.001, 0.1)]
    scores = [j.s["score"]["official_U"] for j in (a, b)]
    seeds = [int(j.raw["seed_policy"]["random_seed"]) for j in (a, b)]
    same_inputs = all(
        a.verify[k] == b.verify[k]
        for k in [
            "common",
            "asset_sha256",
            "requested_seed",
            "images",
            "capture_sha256",
            "patch_sha256",
            "configs",
            "overlays",
        ]
    )
    distinct_session = next(
        p.parent.name for p in (a.job / "native/rollouts").glob("*/*/rollout.asl")
    ) != next(p.parent.name for p in (b.job / "native/rollouts").glob("*/*/rollout.asl"))
    return {
        "group": a.alias,
        "run_ids": [a.label, b.label],
        "basis": "实测与逐步比对",
        "same_pinned_configuration": same_inputs,
        "same_generated_configs": {
            key: a.verify["configs"][key] == b.verify["configs"][key] for key in a.verify["configs"]
        },
        "first_rng_equal": {key: left[key][0] == right[key][0] for key in ("cpu_rng", "cuda_rng")},
        "first_input_equal": left["prepared_input"][0] == right["prepared_input"][0],
        "first_ordered_k_equal": left["ordered_k"][0] == right["ordered_k"][0],
        "timing_comparability": "对照各次资源采样，采样间隔内占用未知。",
        "different_projects": a.verify["project"] != b.verify["project"],
        "different_asl_sessions": distinct_session,
        "fresh_model_loads": all((j.job / "trace/model-loaded.json").is_file() for j in (a, b)),
        "cache_reused": readj(b.job / "launch.json")["asset"]["origin"] == "HIT"
        and a.verify["asset_sha256"] == b.verify["asset_sha256"],
        "requested_seed": a.verify["requested_seed"],
        "observed_seeds": seeds,
        "session_seed_matches": all(x == a.verify["requested_seed"] for x in seeds),
        "force_determinism": a.raw["driver_config"]["model"]["force_determinism"],
        "step_index": "决策与车盒状态均从接管后0开始，每步0.1秒。控制行表示下一个状态的命令。空值表示未发现差异。",
        "comparisons": diffs,
        "xy_m": {
            "mean": float(delta.mean()),
            "peak": float(delta.max()),
            "end": float(delta[-1]),
            "first_above_1um": ids[0],
            "first_above_1mm": ids[1],
            "first_above_10cm": ids[2],
        },
        "official_U": scores,
        "U_difference": scores[1] - scores[0],
        "window_end_s": [j.s["score"]["official_end_s"] for j in (a, b)],
        "limitation": "会话种子不等于进程随机状态。未强制模型逐次重置，只有一对重复，不估计总体方差。",
    }


class Completed:
    def __init__(self, job, result, timing, rep, split):
        self.job = job
        self.qc = result / "qc"
        self.timing = timing
        self.split = split
        self.scene_type = "未标注"
        self.gate = readj(self.qc / "gate.json")
        self.review = result / self.gate["report"]
        self.s = readj(self.review / "summary.json")
        self.native = scored_rollout(readj(self.review / "official-original.json"))
        self.raw = readj(self.review / "evidence.json")
        self.verify = readj(self.job / "setup/verified.json")
        self.rec = readj(self.qc / "recovery.json")
        self.alias = self.verify["clip"]
        self.label = self.alias + "-r" + str(rep)
        self.meta = {
            "run_id": self.label,
            "scene": self.alias,
            "repeat_group": self.alias,
            "role": "首次" if rep == 1 else "重复",
        }
        require(
            self.gate["passed"] and self.gate["review_sha256"] == digest(self.review / "summary.json"),
            "Unverified data",
        )
        require(
            self.raw["log_clip_id"] == self.alias and self.verify["expected"] == self.timing["expected"],
            "Scene identity changed",
        )

    def run_row(self):
        s = self.s
        q = s["execution"]
        score = s["score"]
        d = s["events"]
        m = s["motion"]
        t = s["timing"]
        components = score["native_components"]
        issues = ["score_" + k for k in FAILURES if components[k]]
        if not self.native["passed"]:
            state = "有效驾驶失败"
        elif score["official_U"] == 0:
            state = "有效零进度分"
        else:
            state = "有效驾驶"
        return dict(
            **self.meta,
            split=self.split,
            scene_type=self.scene_type,
            basis="实测与复算",
            status=state,
            native_status=self.native["status"],
            passed=self.native["passed"],
            failure_reason=self.native["failure_reason"],
            full_events="|".join(k for k in ("collision", "fault", "offroad") if d["rollout"][k]),
            technical_failure=False,
            attempted_rollout=True,
            adapter_sha=readj(self.job / "launch.json")["adapter_sha256"][:16],
            cold_start_without_plan=int(q["decisions"] - t["previous_plans_checked"]),
            images_used_unique=self.rec["recording"]["unique_input_images"],
            early_end=q["decisions"] != self.timing["expected"],
            reason="|".join(issues),
            full_fault_first_s=score["after_handover"]["fault"]["first_s"],
            full_fault_s=score["after_handover"]["fault"]["duration_s"],
            full_collision_s=score["after_handover"]["collision_any"]["duration_s"],
            official_U=score["official_U"],
            independent_U=score["recomputed_U"],
            abs_error=score["absolute_delta"],
            **{"score_" + k: v for k, v in components.items()},
            cutoff_reason="|".join(score["end_triggers"]) or "full",
            score_end_s=score["official_end_s"],
            score_frames=score["score_frames"],
            full_s=score["recorded_end_s"],
            full_frames=score["full_frames"],
            first_contact_s=score["after_handover"]["collision_any"]["first_s"],
            **d["rollout"],
            expected_decisions=self.timing["expected"],
            decisions=q["decisions"],
            K=q["k"],
            future_points=q["h"],
            sdk_count=t["sdk_readbacks"],
            selected_confirmed=q["selected_confirmed"],
            index_ties=q["measured_tie_breaks"],
            selected_histogram="|".join(map(str, q["selection_histogram"])),
            previous_checked=t["previous_plans_checked"],
            rng=t["rng_snapshots"],
            camera_count=q["cameras"],
            images=q["camera_frames"],
            exposure_links=t["matched_exposures"],
            warmup=q["prefix_controls"],
            controls=q["controls"],
            solver_failed_steps=q["solver_failure_steps"],
            max_sdk_position_m=t["sdk_max_position_m"],
            sdk_max_rotation_rad=t["sdk_max_rotation_rad"],
            box_max_error_m=q["max_box_error_m"],
            traveled_m=m["travel_m"],
            net_progress_m=m["along_recorded_net_m"],
            reference_net_m=m["reference_net_m"],
            speed_mean_mps=m["signals"]["speed_mps"]["mean"],
            speed_max_mps=m["signals"]["speed_mps"]["max"],
            hard_brakes=m["hard_brake_episodes"],
            hard_brake_s=m["hard_brake_s"],
            peak_decel_mps2=m["max_deceleration_mps2"],
            stop_s=m["stop_s"],
            stop_episodes=m["stop_episodes"],
            restart_count=sum(r["moving_again_s"] is not None for r in self.rec["stop_intervals"]),
            first_stop_s=next((r["first_s"] for r in self.rec["stop_intervals"]), None),
            first_restart_s=next(
                (
                    r["moving_again_s"]
                    for r in self.rec["stop_intervals"]
                    if r["moving_again_s"] is not None
                ),
                None,
            ),
            first_step_error_m=s["plan"]["executed_first_step"]["xy_m"]["mean"],
            first_step_xy_p95_m=s["plan"]["executed_first_step"]["xy_m"]["p95_abs"],
            first_step_lateral_rms_m=s["plan"]["executed_first_step"]["lateral_m"]["rms"],
            first_step_speed_rms_mps=s["plan"]["executed_first_step"]["speed_mps"]["rms"],
            command_count=q["command_stats"]["command_rows"],
            coerced_states=q["coerced_steps"],
            steering_command_rms=q["command_stats"]["driven_commands"]["u_steering_angle"]["rms"],
            longitudinal_command_rms=q["command_stats"]["driven_commands"]["u_longitudinal_actuation"][
                "rms"
            ],
            static_min_clearance_xy_m=s["geometry"]["min_static_clearance_xy_m"],
            static_observed_frames=s["geometry"]["static_frames"],
            native_wrong_lane_s=s["conditions"]["native_wrong_lane_s"],
            **{
                f"{k}_{stat}": m["signals"][k][stat]
                for k in (
                    "a_lon_mps2",
                    "a_lat_mps2",
                    "jerk_lon_mps3",
                    "jerk_lat_mps3",
                    "yaw_rate_radps",
                )
                for stat in ("rms", "peak_abs")
            },
            requested_seed=self.verify["requested_seed"] or None,
            observed_seed=self.raw["seed_policy"]["random_seed"],
            deterministic=self.raw["driver_config"]["model"]["force_determinism"],
            version=s["package"],
            common_fingerprint=self.verify["common"],
            asset_fingerprint=self.verify["asset_sha256"][:16],
            native_build=self.verify["source_revision"][:12],
            edge_revision=self.raw["model_revision"][:12],
            driver_config=self.verify["configs"]["driver-config.yaml"][:16],
            controller_config=self.verify["configs"]["controller-config.yaml"][:16],
            eval_config=self.verify["configs"]["eval-config.yaml"][:16],
            scene_config=self.verify["configs"]["generated-user-config-0.yaml"][:16],
            ego_mask=self.verify["configs"]["ego_mask_overrides.yaml"][:16],
            image=self.raw["image_id"].split(":")[-1][:16],
            strategy=self.raw["driver_config"]["model"]["trajectory_selection"]["strategy"],
            precision=self.raw["model"]["model_dtype"],
        )

    def resource_row(self):
        t = self.s["timing"]
        gpu = np.atleast_2d(np.loadtxt(self.job / "gpu.csv", delimiter=","))
        stage = records(self.job / "trace", "inputs")
        audit = self.job / "occupancy.csv"
        probes = read_csv(audit) if audit.is_file() else []
        external = sum(int(r["external_mib"]) > 0 for r in probes)
        unresolved = sum(int(r["unresolved"]) > 0 for r in probes)
        gpu_note = "仅启动前独占检查和整卡采样"
        if probes:
            gpu_note = "按指定设备和容器采样，间隔内未知"
        extra = {}
        for k in (
            "prepare_sample_ms",
            "process_ms",
            "to_device_ms",
            "pre_sdk_ms",
            "decode_select_ms",
            "hash_ms",
        ):
            m = latency(r[k] for r in stage.values())
            extra.update({k + "_" + v: m[v] for v in ("p50", "mean", "p95")})
        for kind in (
            "driver_rpc",
            "driver_service",
            "controller_rpc",
            "warmup_controller",
            "model",
            "gpu",
            "sdk_write",
        ):
            m = t[kind + "_ms"]
            extra.update({kind + "_ms_" + v: m[v] for v in ("n", "p50", "mean", "p95", "p99")})
        end = (self.qc / "gate.json").stat().st_mtime_ns
        post = (end - (self.job / "launch.json").stat().st_mtime_ns) / 1e9
        if self.review.parent != self.job:
            post = None  # Offline re-evaluation has a different wall clock.
        fields = (
            "driver_rpc_timeouts",
            "controller_rpc_timeouts",
            "driver_rpc_fallbacks",
            "controller_rpc_fallbacks",
            "driver_rpc_errors",
            "controller_rpc_errors",
            "driver_rpc_over100_share",
            "warmup_controller_failures",
        )
        asset = readj(self.job / "launch.json")["asset"]
        fetched = asset["origin"] == "FETCH"
        return dict(
            **self.meta,
            category="有效运行",
            basis="实测与推导",
            launcher_wall_s=t["launcher_wall_s"],
            elapsed_post_est_s=post,
            incl_review_est_s=None if post is None else post + t["launcher_wall_s"],
            compose_wall_s=t["compose_wall_s"],
            non_sdk_service_mean_ms=t["driver_service_ms"]["mean"] - t["model_ms"]["mean"],
            gpu_used_peak_MiB=int(gpu[:, 0].max()),
            gpu_sample_count=len(gpu),
            gpu_isolation=gpu_note,
            compute_samples=len(probes) if probes else None,
            outside_compute_samples=external if probes else None,
            unresolved_compute_samples=unresolved if probes else None,
            gpu_util_mean_pct=float(gpu[:, 1].mean()),
            torch_peak_GiB=t["peak_allocated_gib"],
            sdk_timing_nest=t["model_clock_nested_in_service"],
            **{k: t[k] for k in fields},
            **extra,
            **resources(self.job, self.review.name, self.qc.name),
            cache_check=asset["origin"],
            original_asset_bytes=asset["size"],
            new_cache_logical_bytes=asset["size"] if fetched else 0,
            new_cache_allocated_bytes=Path(asset["path"]).stat().st_blocks * 512 if fetched else 0,
            download_bytes=asset["size"] if fetched else 0,
            downloads=int(fetched),
            plot_error=(self.job / "native/prometheus/metrics_plot_error.txt").exists(),
        )

    def coverage(self):
        rec = self.rec
        m = rec["layers"]
        roots = rec["roots"]
        s = self.s
        a = rec["actors"]
        q = s["execution"]
        r = rec["recording"]
        rows = []

        def add(metric, status, measured, elastic, method="实测", note=""):
            rows.append(
                dict(
                    **self.meta,
                    split=self.split,
                    type=self.scene_type,
                    metric=metric,
                    status=status,
                    value=measured,
                    evidence=elastic,
                    basis=method,
                    note=note,
                )
            )

        add("GT完整根", "已核对", roots["reference_complete"], "plan-metrics.csv")
        add(
            "历史及未来世界时钟",
            "已核对",
            roots["world"],
            "roots.csv",
            note="历史含当前21点，未来64点",
        )
        add("历史自车估计", "已核对", roots["estimated"], "roots.csv")
        add("导航和路线齐备根", "已核对", roots["navigation"], "roots.csv")
        add("ASL世界快照", "已核对", r["actor_pose_frames"], "ASL")
        add(
            "有效对象姿态",
            "已核对",
            a["regular_grid_pairs"],
            "visibility.npz",
            note=f"匹配原始ASL共{a['asl_pairs_matched']}组",
        )
        add(
            "在场掩码",
            "已核对",
            a["actors"],
            "visibility.npz",
            note=f"逐帧{a['min_active']}至{a['max_active']}个对象，{a['actors_with_internal_gaps']}条轨迹有内部缺口",
        )
        add(
            "起点对象持续覆盖未来",
            "已核对",
            roots["t0_actors_future_complete"],
            "roots.csv",
            "推导",
        )
        add(
            "历史对象全程在场",
            "已核对",
            roots["history_complete_for_seen"],
            "roots.csv",
            "推导",
        )
        add(
            "对象集合恒定根",
            "仅诊断",
            roots["constant_actors"],
            "roots.csv",
            "推导",
            "对象进出不等同于数据损坏",
        )
        add(
            "对象类别",
            "已核对",
            "|".join(f"{k}={v}" for k, v in sorted(rec["classes"].items())),
            "actor-index.json",
        )
        add("静态回放物", "已核对", q["static_actors"], "actor-index.json")
        add("动态回放物", "已核对", q["dynamic_actors"], "actor-index.json")
        add(
            "静态层完整性",
            "未观测",
            None,
            "clipgt/obstacle.parquet",
            "未知",
            f"原始{m['raw_obstacles']}条，与实际回放重合{m['overlap_with_replay']}条。无全域有效掩码",
        )
        add(
            "新增对象",
            "已核对",
            rec["speeds"]["transitions"],
            "entrants.csv",
            note=f"其中静态{rec['speeds']['static_entries']}，原生速度无可用记录",
        )
        add(
            "新增对象瞬时速度",
            "不可用" if rec["speeds"]["transitions"] else "无机会",
            None,
            "ASL | sequence_tracks.json",
            "未知",
            "仅姿态和时刻。没有以后帧补速度",
        )
        add(
            "完整BEV",
            "未观测",
            None,
            "visibility.npz",
            "未知",
            "没有把未观测空间当成空闲",
        )
        add(
            "每根持续在场对象数范围",
            "已核对",
            f"{roots['continuous_min']}..{roots['continuous_max']}",
            "roots.csv",
            "推导",
        )
        add(
            "TTC未知采样点",
            "已核对",
            rec["speeds"]["unknown_samples"],
            "proximity.csv",
            "推导",
            f"新增对象出现的帧数{rec['speeds']['entrant_frames']}，另有接管首帧，排除这两类后的未知点共{rec['speeds']['unknown_not_at_entry']}，末帧不外推",
        )
        add(
            "有效车道多边形",
            "仅诊断",
            m["lane_polygons_valid"],
            "clipgt/lane.parquet",
            "推导",
            f"唯一候选车道帧数{m['unique_lane_frames']}，无已核实路权与道路层级",
        )
        error = self.job / "native/prometheus/metrics_plot_error.txt"
        if error.exists():
            add(
                "原生遥测绘图",
                "计算错误",
                None,
                "metrics_plot_error.txt",
                "实测",
                ("HTTP 400" if "HTTP Error 400" in error.read_text() else "绘图错误")
                + "。RPC、SDK与整卡采样独立保存",
            )
        elif (self.job / "native/metrics_plot.png").is_file():
            add("原生遥测绘图", "已核对", 1, "metrics_plot.png")
        else:
            add("原生遥测绘图", "未观测", None, "native")
        a2 = m["surface"]
        add(
            "可行驶面",
            "不可用" if a2["ego_on_surface"] is None else "仅诊断",
            a2["ego_on_surface"],
            "clipgt/drivable_space.parquet",
            "实测",
            f"{a2['status']}，文件记录{a2['source_rows']}，非空几何{a2['geometries']}，无可验证层级不计DAC",
        )
        add(
            "匹配左边界",
            "已核对"
            if m["matched_rails"] == m["lanes"]
            and m["max_rail_error_m"] is not None
            and m["max_rail_error_m"] < 1e-3
            else "待核实",
            m["matched_rails"],
            "clipgt/lane.parquet",
            "推导",
            f"总车道{m['lanes']}，最大平面偏差{m['max_rail_error_m']}米",
        )
        add(
            "道路边界线",
            "仅诊断",
            m["boundary_lines_simple"],
            "clipgt/road_boundary.parquet",
            "推导",
            f"共{m['road_boundaries']}条有效长度的边界，统计有效简单线，侧别和层级未知",
        )
        add(
            "限速",
            "不可用",
            None,
            "surface.csv",
            "未知",
            "候选原值帧数 "
            + json.dumps(m["raw_speed_values"], ensure_ascii=False)
            + "。未核验单位、优先车道和适用性",
        )
        add("路口中心经过帧", "仅诊断", m["intersection_frames"], "surface.csv", "推导")
        add(
            "候选车道关联信号帧",
            "仅诊断",
            m["signal_frames"],
            "associations.json",
            "推导",
            f"静态灯{m['lights']}，关联车道{m['signal_lanes']}",
        )
        add(
            "停止线关联帧",
            "仅诊断",
            m["wait_frames"],
            "associations.json",
            "推导",
            f"关联车道{m['wait_lanes']}",
        )
        add(
            "红灯规则",
            "不可用" if not m["native_phases"] else "待核实",
            None,
            "traffic_light | map.xodr",
            "未知",
            f"原生灯态可用={m['native_phases']}，XODR相位数={m['xodr_phases']}",
        )
        add(
            "STOP采样诊断",
            "仅诊断" if m["stops"] else "无已核验机会",
            m["stops"],
            "stop.json",
            "推导",
            f"满足0.2米每秒阈值{m['stops_met']}次，仅检查有标志关联且实际越线的进路",
        )
        add(
            "停车与重新移动",
            "仅诊断" if rec["stop_intervals"] else "无机会",
            len(rec["stop_intervals"]),
            "motion.csv",
            "推导",
            json.dumps(rec["stop_intervals"], ensure_ascii=False),
        )
        add(
            "合法等待与释放后重启",
            "未观测" if rec["stop_intervals"] else "无机会",
            None,
            "motion.csv",
            "未知",
            "缺少通行许可释放时刻，速度恢复不能证明合法性",
        )
        add(
            "原生wrong_lane累计秒",
            "仅诊断" if s["conditions"]["native_wrong_lane_s"] is not None else "不可用",
            s["conditions"]["native_wrong_lane_s"],
            "windows.csv",
            "推导",
            "逐帧标志，独立车道保持规则另计",
        )
        for k in ("合法路线进度", "任务达成", "让行优先", "跨线规则", "车道保持"):
            add(k, "不可用", None, "conditions.json", "未知", "未提供核验的适用标签")
        add(
            "PET候选区",
            "仅诊断" if rec["pet"] else "无机会",
            len(rec["pet"]),
            "pet-reference.json",
            "推导",
            "按记录参考和回放对象交叉筛选",
        )
        add(
            "执行路径交叉区",
            "仅诊断" if rec["executed_screen"] else "无机会",
            len(rec["executed_screen"]),
            "pet-executed.json",
            "推导",
            "单列观察，不叠加参考分母",
        )
        pdms = s["conditions"]["pdms_style_local"]
        add(
            "PDMS-style",
            "协议未定",
            pdms["value"],
            "conditions.json",
            "未知",
            "缺项 " + "|".join(pdms["missing"]),
        )
        return rows

    def exposures(self):
        d = self.s["events"]
        e = d["exposure"]
        blocks = d["collision_or_offroad_time_blocks"]
        base = {
            **self.meta,
            "scope": "run",
            "basis": "逐帧推导",
            "eligible": e["eligible"],
            "exposure_km": e["km"],
            "any_time_count": blocks["total"],
            "onset_time_count": blocks["at_onset"],
            "ever_time_count": blocks["ever"],
            "collision_only_time_count": d["collision_time_blocks"]["total"],
            "fault_flag_blocks": d["legacy_fault_flag_blocks"],
            "fault_or_off_flag_blocks": d["legacy_fault_or_offroad_flag_blocks"],
            "pair_count": d["pair_episodes"]["total"],
            "pair_onset_count": d["pair_episodes"]["at_onset"],
            "pair_ever_count": d["pair_episodes"]["ever"],
            "objects": d["unique_touching_actors"],
            "pair_contact_samples": d["pair_samples"],
            **d["pair_directions"],
            "pair_left_censored": sum(x["left_censored"] for x in d["pair_details"]),
            "pair_right_censored": sum(x["right_censored"] for x in d["pair_details"]),
            "time_left_censored": sum(x["left_censored"] for x in blocks["episodes"]),
            "time_right_censored": sum(x["right_censored"] for x in blocks["episodes"]),
            "clock_gaps": d["clock_gaps"],
            "complete": d["complete_rollout"],
            "min_xy_m": self.s["geometry"]["min_clearance_xy_m"],
            **d["rollout"],
        }
        for source, prefix in [("pet", "pet"), ("executed_screen", "executed_pet")]:
            obs = self.rec[source]
            counts = Counter(r["status"] for r in obs)
            valid = [r["pet_s"] for r in obs if r["pet_s"] is not None]
            base.update(
                {
                    prefix + "_opportunities": len(obs),
                    prefix + "_measurable": len(valid),
                    prefix + "_min_s": min(valid, default=None),
                    prefix + "_mean_s": float(np.mean(valid)) if valid else None,
                }
            )
            for k in (
                "ego_first",
                "other_first",
                "overlap",
                "not_both_entered",
                "censored",
                "coverage_gap",
                "multiple_passages_review",
            ):
                base[prefix + "_" + k] = counts[k]
        return [
            dict(
                run_id=self.label,
                scene=self.alias,
                scope="run",
                phase=k,
                basis="逐帧推导",
                **v,
                **(
                    {i: x for i, x in base.items() if i not in ("scope", "basis", "run_id", "scene")}
                    if k == "full"
                    else {}
                ),
            )
            for k, v in d["ttc"].items()
        ]


NUMERATORS = (
    "any_time_count",
    "onset_time_count",
    "ever_time_count",
    "pair_count",
    "pair_onset_count",
    "pair_ever_count",
)


def rates(row):
    km = row["exposure_km"]
    for key in NUMERATORS:
        row[key.removesuffix("_count") + "_per_1000km"] = (
            1000 * row[key] / km if km and row["eligible"] else None
        )
        row[key.removesuffix("_count") + "_km_per_event"] = (
            km / row[key] if row[key] and km and row["eligible"] else None
        )
    require(
        row["onset_time_count"] <= row["ever_time_count"] <= row["any_time_count"],
        "Aggregate subset failed",
    )


def event_table(completed):
    rows = []
    for job in completed:
        for r in job.exposures():
            if r["phase"] == "full":
                rates(r)
            rows.append(r)
    groups = sorted({job.alias for job in completed})
    aggregate = []
    for key in groups + ["ALL"]:
        group = [r for r in rows if key == "ALL" or r["scene"] == key]
        valid = [r for r in group if r["phase"] == "full" and r["eligible"] and r["exposure_km"] > 0]
        ids = {r["run_id"] for r in valid}
        for phase in TTCKEYS:
            members = [r for r in group if r["phase"] == phase and r["run_id"] in ids]
            rec = {
                "scene": key,
                "scope": "batch" if key == "ALL" else "scene",
                "phase": phase,
                "eligible_runs": len(ids),
                "basis": "按有效运行合并，距离和时长分别求和",
            }
            for k in (
                "samples",
                "intervals",
                "elapsed_s",
                "valid_s",
                "unknown_s",
                "measured_s",
                "censored_s",
                "censored_samples",
                "missing_samples",
                "below_samples",
            ):
                rec[k] = sum(r[k] for r in members)
            rec["below_s"] = sum((r["below_s"] or 0) for r in members) if rec["valid_s"] else None
            rec["below_share"] = rec["below_s"] / rec["valid_s"] if rec["valid_s"] else None
            for col in ("min_measured_s", "min_sample_s"):
                rec[col] = min((r[col] for r in members if r[col] is not None), default=None)
            if phase == "full":
                rec["eligible"] = bool(ids)
                rec["exposure_km"] = sum(r["exposure_km"] for r in valid)
                for k in NUMERATORS + (
                    "pet_opportunities",
                    "pet_measurable",
                    "pet_ego_first",
                    "pet_other_first",
                    "pet_overlap",
                    "pet_not_both_entered",
                    "pet_censored",
                    "pet_coverage_gap",
                    "pet_multiple_passages_review",
                    "executed_pet_opportunities",
                    "executed_pet_measurable",
                    "executed_pet_ego_first",
                    "executed_pet_other_first",
                    "executed_pet_overlap",
                    "executed_pet_not_both_entered",
                    "executed_pet_censored",
                    "executed_pet_coverage_gap",
                    "executed_pet_multiple_passages_review",
                    "collision_only_time_count",
                    "fault_flag_blocks",
                    "fault_or_off_flag_blocks",
                    "pair_contact_samples",
                    "front",
                    "lateral",
                    "rear",
                    "time_right_censored",
                    "time_left_censored",
                    "clock_gaps",
                    "pair_right_censored",
                    "pair_left_censored",
                ):
                    rec[k] = sum(r[k] for r in valid)
                for k in (
                    "collision",
                    "fault",
                    "offroad",
                    "any_or_off",
                    "fault_or_off",
                ):
                    rec[k + "_rollouts"] = sum(r[k] for r in valid)
                for prefix in ("pet", "executed_pet"):
                    n = rec[prefix + "_measurable"]
                    if n:
                        measured = [r for r in valid if r[prefix + "_measurable"]]
                        rec[prefix + "_min_s"] = min(r[prefix + "_min_s"] for r in measured)
                        rec[prefix + "_mean_s"] = (
                            sum(r[prefix + "_mean_s"] * r[prefix + "_measurable"] for r in measured) / n
                        )
                rates(rec)
            aggregate.append(rec)
    return rows + aggregate


def contact_rows(jobs):
    """Keep pair episodes, time unions and raw flag runs on separate lines."""
    rows = []
    for job in jobs:
        e = job.s["events"]
        a = read_csv(job.review / "windows.csv")
        t = [round(float(r["t_s"]) * 10) for r in a]
        require(t == list(range(len(a))), "Post-handover clock mismatch")
        pairs = defaultdict(dict)
        for row in read_csv(job.review / "pairs.csv"):
            i = round(float(row["t_s"]) * 10)
            group = pairs[row["actor_alias"]]
            require(i not in group, "Duplicate contact sample")
            group[i] = bool(int(row["pair_fault"]))
        for i, r in enumerate(a):
            observed = [actor[i] for actor in pairs.values() if i in actor]
            require(
                bool(observed) == bool(float(r["collision_any"]))
                and any(observed) == bool(float(r["fault"])),
                "Pair union",
            )

        def spans(active):
            indices = np.flatnonzero(active)
            return [u for u in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1) if len(u)]

        def emit(kind, index, slots, flags, detail=None, job=job, a=a):
            start, end = int(slots[0]), int(slots[-1])
            first = next((i for i in slots if flags[i]), None)
            if detail is not None:
                require(
                    start == round(detail["first_s"] * 10)
                    and end == round(detail["last_observed_s"] * 10)
                    and len(slots) == detail["sampled_points"]
                    and detail["risk_at_onset"] == flags[start]
                    and detail["risk_ever"] == (first is not None),
                    "Event mismatch " + kind,
                )
            rec = {
                **job.meta,
                "kind": kind,
                "ordinal": index,
                "first_s": start / 10,
                "last_observed_s": end / 10,
                "elapsed_s": (min(end + 1, len(a) - 1) - start) / 10,
                "samples": len(slots),
                "in_score_samples": sum(a[i]["in_score"] == "True" for i in slots),
                "flag_at_onset": bool(flags[start]),
                "flag_ever": first is not None,
                "flag_first_s": first / 10 if first is not None else None,
                "left_censored": detail["left_censored"] if detail else start == 0,
                "right_censored": detail["right_censored"] if detail else end == len(a) - 1,
                "basis": "10 Hz复核，按kind单独计数",
            }
            if kind == "collision_time":
                for direction in ("rear", "front", "lateral"):
                    ix = [i for i in slots if float(a[i]["collision_" + direction])]
                    rec[direction + "_frames"] = len(ix)
                    rec[direction + "_first_s"] = ix[0] / 10 if ix else None
            rows.append(rec)

        j = 0
        for group in pairs.values():
            for u in spans([i in group for i in t]):
                emit("pair", j + 1, u, group, e["pair_details"][j])
                j += 1
        require(j == e["pair_episodes"]["total"], "Pair count")
        for kind, field, flag, ref in (
            ("collision_time", "collision_any", "fault", "collision_time_blocks"),
            (
                "any_time",
                "any_or_off",
                "fault_or_off",
                "collision_or_offroad_time_blocks",
            ),
            ("fault_flag", "fault", "fault", "legacy_fault_flag_blocks"),
            (
                "fault_or_off_flag",
                "fault_or_off",
                "fault_or_off",
                "legacy_fault_or_offroad_flag_blocks",
            ),
        ):
            intervals = spans([float(r[field]) for r in a])
            flags = [bool(float(r[flag])) for r in a]
            episodes = e[ref]["episodes"] if isinstance(e[ref], dict) else [None] * e[ref]
            for n, (u, d) in enumerate(zip(intervals, episodes, strict=True), 1):
                emit(kind, n, u, flags, d)
    return rows


def scene_rows(jobs):
    items = []
    for name in sorted({j.alias for j in jobs}):
        group = [j for j in jobs if j.alias == name]
        rows = [j.run_row() for j in group]
        result = {
            "scene": name,
            "split": group[0].split,
            "scene_type": group[0].scene_type,
            "runs": len(group),
            "run_ids": "|".join(j.label for j in group),
            "basis": "同场景内按运行等权，暴露另按总里程计算",
        }
        for field in (
            "official_U",
            "net_progress_m",
            "traveled_m",
            "low_ttc_valid_s",
            "matched_t0_mean_m",
            "matched_ADE_64_m",
            "matched_FDE_64_m",
        ):
            if field == "low_ttc_valid_s":
                nums = [j.s["events"]["ttc"]["full"]["below_s"] for j in group]
            elif field.startswith("matched_"):
                key = field.replace("_64_", "_")
                nums = [
                    next(w[key] for w in j.s["plan"]["matched_windows"] if w["horizon_s"] == 6.4)
                    for j in group
                ]
            else:
                nums = [r[field] for r in rows]
            valid = [v for v in nums if v is not None]
            result[field + "_n"] = len(valid)
            result[field + "_mean"] = sum(valid) / len(valid) if valid else None
            result[field + "_min"] = min(valid, default=None)
            result[field + "_max"] = max(valid, default=None)
        items.append(result)
    return items


def opportunities(jobs):
    rows = []
    for j in jobs:
        for key, label in [
            ("pet", "参考路径交叉"),
            ("executed_screen", "执行路径交叉"),
        ]:
            for candidate in j.rec[key]:
                fields = (
                    "category",
                    "angle_deg",
                    "height_gap_m",
                    "in_mapped_intersection",
                    "ego_samples",
                    "other_samples",
                    "common_observed",
                    "ego_enter_s",
                    "ego_exit_s",
                    "other_enter_s",
                    "other_exit_s",
                    "pet_s",
                )
                observations = {}
                record = j.qc / "intervals.json"
                if record.is_file():
                    screen = "reference" if key == "pet" else "executed"
                    (evidence,) = (
                        d
                        for d in readj(record)
                        if d["screen"] == screen and d["ordinal"] == candidate["pair"]
                    )
                    require(evidence["status"] == candidate["status"], "PET status changed")
                    for kind in ("ego", "other"):
                        slots = evidence[kind + "_occupied_indices"]
                        require(
                            len(slots) == candidate[kind + "_samples"],
                            "PET count changed",
                        )
                        if slots and slots == list(range(slots[0], slots[-1] + 1)):
                            start, end = evidence[kind + "_bounds"]
                            observations[kind + "_first_occupied_s"] = slots[0] / 10
                            observations[kind + "_last_occupied_s"] = slots[-1] / 10
                            observations[kind + "_left_censored"] = slots[0] == start
                            observations[kind + "_right_censored"] = slots[-1] == end
                            if (
                                slots[-1] < end
                                and candidate["common_observed"] == j.s["score"]["full_frames"]
                            ):
                                observations[kind + "_observed_exit_s"] = (slots[-1] + 1) / 10
                rows.append(
                    dict(
                        **j.meta,
                        **observations,
                        screen=label,
                        ordinal=candidate["pair"],
                        status=candidate["status"],
                        **{k: candidate.get(k) for k in fields},
                        basis="几何诊断，10 Hz足迹进出",
                    )
                )
        for i, stop in enumerate(j.rec["layers"]["stop_samples"], 1):
            fields = (
                "t_s",
                "implicit",
                "approach_samples",
                "min_speed_mps",
                "stop_points",
                "threshold_met",
                "first_stop_s",
                "motion_resumed_s",
            )
            rows.append(
                dict(
                    **j.meta,
                    screen="STOP前缘越线",
                    ordinal=i,
                    status="threshold_met" if stop["threshold_met"] else "above_threshold",
                    **{k: stop[k] for k in fields},
                    basis="关联标志和上游车道，非法律判定",
                )
            )
        for i, period in enumerate(j.rec["stop_intervals"], 1):
            fields = ("first_s", "stopped_s", "left_censored", "moving_again_s")
            rows.append(
                dict(
                    **j.meta,
                    screen="停车",
                    ordinal=i,
                    status="resumed" if period["moving_again_s"] is not None else "right_censored",
                    **{k: period[k] for k in fields},
                    basis="速度阈值，末帧不外推",
                )
            )
    return rows


def budget(rows):
    """Extrapolate with observed single-run ranges, excluding unsupported fixed costs."""
    valid = [r for r in rows if r["category"] == "有效运行"]
    assets = [r for r in rows if r["category"] == "新增唯一缓存"]
    fetched = [r for r in assets if r["downloads"]]
    projections = []
    for n in (100, 875):
        for name, op in (("min", min), ("mean", np.mean), ("max", max)):

            def estimate(group, k, n=n, op=op):
                return float(n * op([r[k] for r in group]))

            projections.append(
                {
                    "category": "预算",
                    "projected_n": n,
                    "bound": name,
                    "basis": "逐项样本最小值、均值或最大值乘假定数量。各列有重叠",
                    "projected_launch_h": estimate(valid, "launcher_wall_s") / 3600,
                    "projected_with_checks_h": estimate(valid, "incl_review_est_s") / 3600,
                    "projected_run_GiB": estimate(valid, "run_allocated_bytes") / 2**30,
                    "projected_cache_all_hit_GiB": 0,
                    "projected_cache_all_new_GiB": estimate(assets, "new_cache_allocated_bytes") / 2**30,
                    "projected_download_none_cached_h": estimate(fetched, "download_s") / 3600,
                }
            )
    return projections


def build(jobs, output):
    output.mkdir(parents=True)
    runs, checks, disk = [], [], []
    coverage = []
    windows = []
    for j in jobs:
        runs.append(j.run_row())
        disk.append(j.resource_row())
        checks.extend({**j.meta, **item} for item in read_csv(j.qc / "checks.csv"))
        checks.append(
            {
                **j.meta,
                "check": "native_telemetry_plot",
                "expected": "可用",
                "observed": "渲染失败" if disk[-1]["plot_error"] else "无报错",
                "status": "WARN" if disk[-1]["plot_error"] else "PASS",
                "applicability": "原生可选",
                "impact": "仅附图" if disk[-1]["plot_error"] else "无",
                "reason": "独立资源记录完整" if disk[-1]["plot_error"] else "",
            }
        )
        coverage.extend(j.coverage())
        if disk[-1]["outside_compute_samples"]:
            checks.append(
                {
                    **j.meta,
                    "check": "exclusive_gpu_during_rollout",
                    "expected": "持续独占",
                    "observed": "采样发现额外进程",
                    "status": "WARN",
                    "applicability": "资源",
                    "impact": "整卡显存与延迟仅作环境观测",
                    "reason": disk[-1]["gpu_isolation"],
                }
            )
        windows.extend({**j.meta, **row} for row in j.s["plan"]["matched_windows"])
    exposure = event_table(jobs)
    table(output / "scenes.csv", scene_rows(jobs))
    contacts = contact_rows(jobs)
    if contacts:
        table(output / "events.csv", contacts)
    detail = opportunities(jobs)
    if detail:
        table(output / "opportunities.csv", detail)
    table(
        output / "runs.csv",
        runs,
        list(
            dict.fromkeys(
                [
                    "run_id",
                    "scene",
                    "role",
                    "repeat_group",
                    "status",
                    "technical_failure",
                    "attempted_rollout",
                    "official_U",
                    "independent_U",
                    "abs_error",
                    "reason",
                ]
                + [k for r in runs for k in r]
            )
        ),
    )
    table(output / "checks.csv", checks)
    table(output / "matched_windows.csv", windows)
    table(output / "coverage.csv", coverage)
    table(output / "exposure.csv", exposure)
    table(output / "resources.csv", disk)
