#!/usr/bin/env python3
"""Frozen Cosmos-Reason2 + flow expert controller, exporter and model worker.

Run this file with the system ROS Python. It starts the same file with the
training environment Python for GPU inference, keeping ROS and torch separate.
The exported model directory is self-contained and contains no training data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

PROTOCOL = "cosmos_flow_request_v1"
POLICY = "cosmos_reason2_flow_policy"
BUNDLE_FORMAT = "cosmos_reason2_flow_policy_v1"
WIRE = "@COSMOS_POLICY@"
CAMERAS = ("front_wide", "front_tele", "cross_left", "cross_right")
OFFSETS = (-400_000_000, -200_000_000, 0)
HISTORY_MOTION_SOURCE = "training_pose_time_xy_v1"
DEFAULT_WORKSPACE = Path("/home/wly/projects/alpasim_ros2_ws")
DEFAULT_TRAINING = Path("/home/wly/projects/sft_alpamayo_type")
if __package__:
    from .workspace_layout import workspace_root
else:
    from workspace_layout import workspace_root

DEFAULT_MODELS = workspace_root().parent / ".local/ros-models" / POLICY


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def finite(values):
    if not all(
        isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    ):
        raise ValueError("Nonfinite observation")


def quaternion(q):
    finite(q)
    if len(q) != 4:
        raise ValueError("Expected xyzw quaternion")
    length = math.sqrt(sum(v * v for v in q))
    if length < 1e-12:
        raise ValueError("Zero quaternion")
    return [v / length for v in q]


def qyaw(q):
    x, y, z, w = quaternion(q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def interpolated_state(states, target, max_gap_ns=150_000_000):
    import bisect

    times = [s["stamp_ns"] for s in states]
    index = bisect.bisect_left(times, target)
    if index < len(times) and times[index] == target:
        result = dict(states[index])
    else:
        if index == 0 or index == len(times):
            raise ValueError(
                "Insufficient actual ego history; use the dedicated 2s warmup profile"
            )
        lower, upper = states[index - 1], states[index]
        gap = upper["stamp_ns"] - lower["stamp_ns"]
        if gap <= 0 or gap > max_gap_ns:
            raise ValueError("Ego history has a timestamp gap")
        weight = (target - lower["stamp_ns"]) / gap
        # The dataset interpolates planar yaw along its shortest arc, not a
        # full 3D quaternion (which differs when roll/pitch are nonzero).
        lower_yaw, upper_yaw = qyaw(lower["quaternion"]), qyaw(upper["quaternion"])
        yaw_delta = math.atan2(
            math.sin(upper_yaw - lower_yaw), math.cos(upper_yaw - lower_yaw)
        )
        yaw = lower_yaw + weight * yaw_delta
        result = {
            "stamp_ns": target,
            "quaternion": [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
        }
        for key in (
            "position",
            "linear_velocity",
            "linear_acceleration",
            "angular_velocity",
        ):
            result[key] = [
                (1 - weight) * x + weight * y
                for x, y in zip(lower[key], upper[key], strict=True)
            ]
    for key in (
        "position",
        "linear_velocity",
        "linear_acceleration",
        "angular_velocity",
    ):
        if len(result[key]) != 3:
            raise ValueError("Expected three-dimensional motion vectors")
        finite(result[key])
    result["quaternion"] = quaternion(result["quaternion"])
    return result


def pose_time_motion(samples):
    """Match annotation Step 2's XY pose-derived point speed/acceleration.

    Runtime force-GT warmup can move the rig with zero dynamic fields.
    Endpoint and interior averaging deliberately follow the dataset reader.
    """
    durations = [
        (second["stamp_ns"] - first["stamp_ns"]) / 1e9
        for first, second in zip(samples, samples[1:])
    ]
    if not durations or any(dt <= 0 for dt in durations):
        raise ValueError("Pose-time motion requires increasing timestamps")

    def point_values(interval_values):
        return (
            [interval_values[0]]
            + [
                (
                    interval_values[i - 1] * durations[i - 1]
                    + interval_values[i] * durations[i]
                )
                / (durations[i - 1] + durations[i])
                for i in range(1, len(samples) - 1)
            ]
            + [interval_values[-1]]
        )

    speeds = point_values(
        [
            math.hypot(
                second["position"][0] - first["position"][0],
                second["position"][1] - first["position"][1],
            )
            / dt
            for first, second, dt in zip(samples, samples[1:], durations)
        ]
    )
    accelerations = point_values(
        [(speeds[i + 1] - speeds[i]) / dt for i, dt in enumerate(durations)]
    )
    return speeds, accelerations


def build_history(states, anchor_ns):
    """Observed poses -> the dataset's planar, pose-time history contract."""
    states = sorted(states, key=lambda s: s["stamp_ns"])
    if len({s["stamp_ns"] for s in states}) != len(states):
        raise ValueError("Duplicate ego timestamps")
    if not states or states[-1]["stamp_ns"] != anchor_ns:
        raise ValueError("Request must end at its exact observation anchor")
    samples = [
        interpolated_state(states, anchor_ns + (i - 15) * 100_000_000)
        for i in range(16)
    ]
    anchor = samples[-1]
    anchor_yaw = qyaw(anchor["quaternion"])
    c, s = math.cos(anchor_yaw), math.sin(anchor_yaw)
    speeds, accelerations = pose_time_motion(samples)
    points = []
    for i, (state, speed, acceleration) in enumerate(
        zip(samples, speeds, accelerations, strict=True)
    ):
        dx = state["position"][0] - anchor["position"][0]
        dy = state["position"][1] - anchor["position"][1]
        yaw = qyaw(state["quaternion"]) - anchor_yaw
        points.append(
            {
                "relative_time": (i - 15) / 10,
                "relative_x": c * dx + s * dy,
                "relative_y": -s * dx + c * dy,
                "sin_relative_yaw": math.sin(yaw),
                "cos_relative_yaw": math.cos(yaw),
                "speed": speed,
                "longitudinal_acceleration": acceleration,
                "yaw_rate": state["angular_velocity"][2],
            }
        )
    return {
        "profile": "ego_history_16x10hz_v0.1",
        "frame": "anchor_ego",
        "point_count": 16,
        "interval_ns": 100_000_000,
        "span_ns": 1_500_000_000,
        "points": points,
    }


def navigation(route, anchor_ns, mode="route_heading", action=None, text=None):
    """Coarse route instruction; not the annotation pipeline's full map logic."""
    if action is not None:
        if action not in {"straight", "left", "right", "unknown"}:
            raise ValueError("Unsupported navigation action")
        if action == "unknown":
            text = None
        elif not text:
            text = {
                "straight": "Continue along the road.",
                "left": "Follow the left branch ahead.",
                "right": "Follow the right branch ahead.",
            }[action]
        return {
            "action": action,
            "text": text,
            "quality_status": "unknown" if action == "unknown" else "usable",
            "source": "manual_override",
        }
    unknown = {
        "action": "unknown",
        "text": None,
        "quality_status": "unknown",
        "source": mode,
    }
    if mode == "unknown" or route is None or route["stamp_ns"] != anchor_ns:
        return unknown
    points = route["points"]
    usable = [
        p
        for p in points
        if len(p) >= 2 and all(math.isfinite(v) for v in p) and p[0] > 0
    ]
    far = [p for p in usable if math.hypot(p[0], p[1]) >= 20]
    if not far:
        return unknown
    point = far[0]
    bearing = math.degrees(math.atan2(point[1], point[0]))
    if abs(bearing) <= 10:
        action, text = "straight", "Continue along the road."
    elif abs(bearing) >= 25:
        action = "left" if bearing > 0 else "right"
        text = f"Follow the {action} branch ahead."
    else:
        return unknown
    return {
        "action": action,
        "text": text,
        "quality_status": "usable",
        "source": "runtime_route_heading_v1",
    }


def select_images(cache, anchor_ns, tolerance_ns=40_000_000):
    selected = []
    for offset in OFFSETS:
        target = anchor_ns + offset
        for camera in CAMERAS:
            candidates = [t for t in cache[camera] if t <= target]
            if not candidates:
                raise ValueError(f"Missing past image: {camera}, t={target}")
            stamp = max(candidates)
            if target - stamp > tolerance_ns:
                raise ValueError(
                    f"Image too old: {camera}, age={(target-stamp)/1e6:.1f}ms"
                )
            selected.append((camera, offset, stamp, cache[camera][stamp]))
    return selected


def export_model(
    training_root, model_root, expert_checkpoint=None, stage1_checkpoint=None
):
    """Copy selected inference assets, never optimizer states or condition caches."""
    training_root, model_root = (
        Path(training_root).expanduser().resolve(),
        Path(model_root).expanduser().resolve(),
    )
    if model_root.exists():
        raise FileExistsError(
            f"Model bundle already exists: {model_root}; choose a new directory to export again"
        )
    settings = tomllib.loads((training_root / "configs/default.toml").read_text())
    local = training_root / "configs/local.toml"
    if local.is_file():
        for section, values in tomllib.loads(local.read_text()).items():
            settings[section].update(values)
    expert = (
        Path(expert_checkpoint).expanduser()
        if expert_checkpoint
        else Path(
            read_json(training_root / "reports/stage2_full_train.json")[
                "best_checkpoint"
            ]
        )
    )
    expert = (training_root / expert).resolve()
    expert_meta = read_json(expert / "checkpoint.json")
    if expert_meta["format"] != "flow_expert_full_v0.1":
        raise ValueError(
            "Export a full-data expert checkpoint, not an overfit/smoke checkpoint"
        )
    stage1 = (
        Path(stage1_checkpoint).expanduser()
        if stage1_checkpoint
        else Path(expert_meta["identity"]["stage1_checkpoint"])
    )
    stage1 = (training_root / stage1).resolve()
    stage1_meta = read_json(stage1 / "checkpoint.json")
    if stage1_meta["phase"] != "stage1_full_v0.1":
        raise ValueError("Export a full-data Stage1 checkpoint")
    base = (training_root / Path(settings["paths"]["model_dir"]).expanduser()).resolve()
    codec_root = training_root / "artifacts/trajectory_codec"
    pointer = read_json(codec_root / "active_codec.json")
    codec_file = (codec_root / pointer["bundle_directory"] / "codec.json").resolve()
    codec = read_json(codec_file)
    if not (
        expert_meta["identity"]["codec_sha256"]
        == stage1_meta["identity"]["codec_sha256"]
        == codec["codec_sha256"]
    ):
        raise ValueError("Expert, Stage1 and active codec do not match")
    if Path(expert_meta["identity"]["stage1_checkpoint"]).name != stage1.name:
        raise ValueError("Expert and requested Stage1 checkpoint do not match")
    for path in (
        base / "config.json",
        expert / "expert.safetensors",
        stage1 / "trainable.safetensors",
        training_root / "src/sft_alpamayo/expert_conditioning.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (
        not (base / "model.safetensors").is_file()
        and not (base / "model.safetensors.index.json").is_file()
    ):
        raise FileNotFoundError("Missing base model weights")
    model_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=model_root.name + ".export-", dir=model_root.parent)
    )
    try:
        print(f"Copying base model -> {temporary/'base'}", flush=True)
        shutil.copytree(
            base,
            temporary / "base",
            ignore=shutil.ignore_patterns(".cache", "__pycache__", ".git"),
        )
        (temporary / "stage1").mkdir()
        for name in ("trainable.safetensors", "checkpoint.json"):
            shutil.copy2(stage1 / name, temporary / "stage1" / name)
        shutil.copytree(stage1 / "lora_config", temporary / "stage1/lora_config")
        (temporary / "expert").mkdir()
        for name in ("expert.safetensors", "checkpoint.json"):
            shutil.copy2(expert / name, temporary / "expert" / name)
        shutil.copy2(codec_file, temporary / "codec.json")
        shutil.copytree(
            training_root / "src/sft_alpamayo",
            temporary / "runtime/sft_alpamayo",
            ignore=lambda d, names: [
                n
                for n in names
                if n == "__pycache__"
                or (Path(d, n).is_file() and not n.endswith(".py"))
            ],
        )
        runtime = {
            k: settings["model"][k]
            for k in (
                "load_in_4bit",
                "dtype",
                "attn_implementation",
                "min_pixels",
                "max_pixels",
                "max_sequence_length",
            )
        }
        manifest = {
            "format": BUNDLE_FORMAT,
            "policy": POLICY,
            "model_settings": runtime,
            "expert_architecture": expert_meta["architecture"],
            "sampling_steps": 10,
            "max_new_tokens": 1024,
            "source_stage1": str(stage1),
            "source_expert": str(expert),
            "source_base": str(base),
            "training_source": str(training_root),
            "horizon_seconds": 3.0,
            "trajectory_points": 30,
            "source_weights_modified": False,
        }
        write_json(temporary / "bundle.json", manifest)
        temporary.rename(model_root)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    print(
        json.dumps(
            {
                "status": "EXPORTED",
                "model_root": str(model_root),
                "stage1": str(stage1),
                "expert": str(expert),
                "copied_bytes": sum(
                    p.stat().st_size for p in model_root.rglob("*") if p.is_file()
                ),
            },
            indent=2,
        )
    )


class FrozenPolicy:
    def __init__(
        self, root, device="cuda", no_4bit=False, dtype=None, sampling_steps=None
    ):
        root = Path(root).expanduser().resolve()
        manifest = read_json(root / "bundle.json")
        if manifest["format"] != BUNDLE_FORMAT:
            raise ValueError("Unknown model bundle format")
        sys.path.insert(0, str(root / "runtime"))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from safetensors.torch import load_file
        from sft_alpamayo.config import ModelSettings
        from sft_alpamayo.expert import FlowTrajectoryExpert
        from sft_alpamayo.expert_config import ExpertConfig
        from sft_alpamayo.modeling import load_processor
        from sft_alpamayo.stage1_config import Stage1Config
        from sft_alpamayo.stage1_model import load_stage1_model
        from sft_alpamayo.trajectory import TrajectoryCodec
        from sft_alpamayo.trajectory_tokens import register_trajectory_tokens

        self.torch = torch
        self.device = str(device)
        self.dtype = dtype or (
            "float32" if device == "cpu" else manifest["model_settings"]["dtype"]
        )
        settings = SimpleNamespace(
            model=ModelSettings(**{**manifest["model_settings"], "dtype": self.dtype}),
            paths=SimpleNamespace(model_dir=root / "base"),
        )
        self.codec = TrajectoryCodec.load(root / "codec.json")
        self.processor, _ = load_processor(settings, model_path=root / "base")
        self.token_map = register_trajectory_tokens(
            self.processor.tokenizer, self.codec
        )
        meta = read_json(root / "stage1/checkpoint.json")
        saved = meta["identity"]["token_map"]
        if (
            list(self.token_map.bin_ids) != saved["bin_token_ids"]
            or self.token_map.start_id != saved["start_id"]
            or self.token_map.end_id != saved["end_id"]
        ):
            raise ValueError("Exported tokenizer and Stage1 token IDs differ")
        lora = read_json(root / "stage1/lora_config/adapter_config.json")
        adapter = Stage1Config(
            root,
            lora_rank=lora["r"],
            lora_alpha=lora["lora_alpha"],
            gradient_checkpointing=False,
        )
        self.model, _ = load_stage1_model(
            settings,
            root / "base",
            self.token_map,
            adapter,
            device=device,
            no_4bit=no_4bit or device == "cpu",
            dtype_override=self.dtype,
        )
        parameters = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        state = load_file(root / "stage1/trainable.safetensors", device="cpu")
        if set(parameters) != set(state):
            raise ValueError("Stage1 checkpoint parameter names differ")
        with torch.no_grad():
            for name, parameter in parameters.items():
                if (
                    state[name].shape != parameter.shape
                    or not torch.isfinite(state[name]).all()
                ):
                    raise ValueError(f"Invalid Stage1 tensor: {name}")
                parameter.copy_(state[name].to(parameter.device, parameter.dtype))
        del state, parameters
        self.model.requires_grad_(False).eval()
        self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        arch = manifest["expert_architecture"]
        weights = load_file(root / "expert/expert.safetensors", device="cpu")
        encoding = arch.get("input_encoding", "legacy_linear")
        time_size = (
            int(weights["time_mlp.0.weight"].shape[1])
            if encoding == "legacy_linear"
            else 128
        )
        config = ExpertConfig(
            output_dir=root,
            hidden_size=arch["hidden_size"],
            intermediate_size=arch["intermediate_size"],
            time_embedding_size=time_size,
            input_encoding=encoding,
            sampling_steps=sampling_steps or manifest["sampling_steps"],
            max_new_tokens=manifest["max_new_tokens"],
        )
        self.expert = FlowTrajectoryExpert(self.model.config.text_config, config)
        if set(weights) != set(self.expert.state_dict()) or any(
            not torch.isfinite(v).all() for v in weights.values()
        ):
            raise ValueError("Invalid expert weights")
        self.expert.load_state_dict(weights, strict=True)
        del weights
        self.expert.to(device).requires_grad_(False).eval()
        self.max_sequence_length = settings.model.max_sequence_length
        self.max_new_tokens = config.max_new_tokens
        if any(
            p.requires_grad for m in (self.model, self.expert) for p in m.parameters()
        ):
            raise ValueError("Inference weights were not completely frozen")

    def infer(self, payload):
        import numpy as np
        from PIL import Image
        from sft_alpamayo.expert_conditioning import generate_condition
        from sft_alpamayo.expert_full_eval import sampled_actions
        from sft_alpamayo.prompts import build_messages
        from sft_alpamayo.trajectory import integrate_actions

        expected = [(camera, offset) for offset in OFFSETS for camera in CAMERAS]
        if [(f["camera"], f["offset_ns"]) for f in payload["images"]] != expected:
            raise ValueError(
                "Expected 12 time-major camera frames in the training order"
            )
        if len(payload["history"]["points"]) != 16:
            raise ValueError("Expected 16 observed motion-history points")
        frames = tuple(
            SimpleNamespace(camera_name=f["camera"], relative_time_ns=f["offset_ns"])
            for f in payload["images"]
        )
        observed = SimpleNamespace(
            model_input={
                "ego_history": payload["history"],
                "navigation": {"navigation": payload["navigation"]},
            },
            frames=frames,
        )
        messages = build_messages(observed, request_trajectory=True)
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images = []
        try:
            for frame in payload["images"]:
                with Image.open(frame["path"]) as image:
                    images.append(image.convert("RGB"))
            values = self.processor(
                text=[prompt], images=images, return_tensors="pt", padding=False
            )
        finally:
            for image in images:
                image.close()
        allowed = {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
        if set(values) - allowed:
            raise ValueError("Unexpected model inputs")
        observation = {k: v.to(self.device) for k, v in values.items()}
        torch = self.torch
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            condition, record = generate_condition(
                self.model,
                observation,
                self.processor,
                self.token_map,
                max_new_tokens=self.max_new_tokens,
                max_sequence_length=self.max_sequence_length,
                device=self.device,
                dtype_name=self.dtype,
                allow_invalid_reasoning=True,
            )
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            prefix_done = time.perf_counter()
            normalized = sampled_actions(
                self.expert, condition, 1, int(payload["seed"]), self.device, self.dtype
            )[0]
            physical = np.asarray(normalized) * self.codec.std + self.codec.mean
            bounded = np.clip(physical, -self.codec.spec.limits, self.codec.spec.limits)
            trajectory, speeds = integrate_actions(
                bounded, payload["history"]["points"][-1]["speed"], self.codec.spec
            )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        if not np.isfinite(trajectory).all():
            raise ValueError("Nonfinite integrated trajectory")
        return {
            "trajectory": trajectory.tolist(),
            "controls": bounded.tolist(),
            "speeds": speeds[1:].tolist(),
            "prefix_seconds": prefix_done - started,
            "action_seconds": time.perf_counter() - prefix_done,
            "reasoning_text": record["reasoning_text"],
            "reasoning_schema_valid": record["reasoning_schema_valid"],
            "clipped_values": int((bounded != physical).sum()),
            "numeric_trajectory_tokens_generated": 0,
        }


def worker_main(args):
    protocol_output = sys.stdout
    sys.stdout = sys.stderr

    def emit(value):
        protocol_output.write(
            WIRE + json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
        )
        protocol_output.flush()

    try:
        policy = FrozenPolicy(
            args.model_root, args.device, args.no_4bit, args.dtype, args.sampling_steps
        )
        emit(
            {
                "status": "ready",
                "device": policy.device,
                "dtype": policy.dtype,
                "trainable_parameters": 0,
                "expert_parameters": sum(p.numel() for p in policy.expert.parameters()),
                "runtime_path": str(
                    Path(sys.modules["sft_alpamayo"].__file__).resolve()
                ),
            }
        )
    except Exception as error:
        traceback.print_exc()
        emit({"status": "error", "error": f"{type(error).__name__}: {error}"})
        return 1
    if args.check_model:
        return 0
    for line in sys.stdin:
        request_id = None
        try:
            payload = json.loads(line)
            request_id = payload["request_id"]
            emit(
                {
                    "status": "ok",
                    "request_id": request_id,
                    "output": policy.infer(payload),
                }
            )
        except Exception as error:
            traceback.print_exc()
            emit(
                {
                    "status": "error",
                    "request_id": request_id,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    return 0


class ModelWorker:
    def __init__(self, args, log):
        command = [
            str(args.model_python),
            str(Path(__file__).resolve()),
            "--worker",
            "--model-root",
            str(args.model_root),
            "--device",
            args.device,
        ]
        if args.no_4bit:
            command.append("--no-4bit")
        if args.dtype:
            command.extend(["--dtype", args.dtype])
        if args.sampling_steps:
            command.extend(["--sampling-steps", str(args.sampling_steps)])
        env = dict(os.environ)
        # ROS uses system Python; the worker uses only its own venv and bundle.
        env.pop("PYTHONPATH", None)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.messages = queue.Queue()

        def read():
            for line in self.process.stdout:
                if line.startswith(WIRE):
                    try:
                        self.messages.put(json.loads(line.removeprefix(WIRE)))
                    except ValueError as error:
                        self.messages.put({"status": "error", "error": str(error)})
                elif line.strip():
                    log(line.rstrip())
            self.messages.put({"status": "error", "error": "Model worker exited"})

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        try:
            ready = self.receive(args.worker_start_timeout_s)
        except BaseException:
            self.close()
            raise
        if ready["status"] != "ready":
            self.close()
            raise RuntimeError(ready.get("error", "Model worker failed to load"))
        log(f"Frozen policy ready: {ready}")

    def receive(self, timeout):
        try:
            return self.messages.get(timeout=timeout)
        except queue.Empty as error:
            raise TimeoutError("Model worker response timed out") from error

    def infer(self, payload, timeout):
        if self.process.poll() is not None:
            raise RuntimeError("Model worker is no longer running")
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.process.stdin.flush()
        result = self.receive(timeout)
        if result.get("request_id") != payload["request_id"]:
            raise RuntimeError("Worker returned an unmatched request")
        if result["status"] != "ok":
            raise RuntimeError(result.get("error", "Model inference failed"))
        return result["output"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


def ros_main(args, ros_args):
    import rclpy
    from alpasim_msgs.msg import EgoTrajectory, TrajectoryPoint
    from PIL import Image
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image as ImageMessage
    from std_msgs.msg import String

    rclpy.init(args=ros_args)

    class Planner(Node):
        def __init__(self):
            super().__init__("cosmos_flow_trajectory_planner")
            self.lock = threading.Condition()
            self.images = {name: OrderedDict() for name in CAMERAS}
            self.session = None
            self.busy = None
            self.closed = False
            self.seen = set()
            self.pool = ThreadPoolExecutor(max_workers=1)
            args.log_dir.mkdir(parents=True, exist_ok=True)
            self.log = (args.log_dir / "policy_inference.jsonl").open(
                "a", encoding="utf-8", buffering=1
            )
            reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.output = self.create_publisher(
                EgoTrajectory,
                args.output_topic,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE),
            )
            self.response = self.create_publisher(String, args.response_topic, reliable)
            self.create_subscription(
                String, args.session_topic, self.session_callback, latched
            )
            self.create_subscription(
                String, args.request_topic, self.request_callback, reliable
            )
            for camera in CAMERAS:
                self.create_subscription(
                    ImageMessage,
                    f"/alpasim/camera/{camera}/image",
                    lambda message, camera=camera: self.image_callback(camera, message),
                    QoSProfile(depth=32, reliability=ReliabilityPolicy.RELIABLE),
                )
            self.worker = ModelWorker(
                args, lambda message: self.get_logger().info(message)
            )

        def image_callback(self, camera, message):
            stamp = int(message.header.stamp.sec) * 10**9 + int(
                message.header.stamp.nanosec
            )
            with self.lock:
                self.images[camera][stamp] = message
                self.images[camera] = OrderedDict(sorted(self.images[camera].items()))
                while len(self.images[camera]) > 64:
                    self.images[camera].popitem(last=False)
                self.lock.notify_all()

        def session_callback(self, message):
            try:
                record = json.loads(message.data)
                if record["protocol"] != PROTOCOL:
                    raise ValueError("Unknown session protocol")
                with self.lock:
                    if (
                        record["event"] == "start"
                        and self.session != record["session_uuid"]
                    ):
                        self.session = record["session_uuid"]
                        self.images = {name: OrderedDict() for name in CAMERAS}
                        self.seen.clear()
                    elif (
                        record["event"] == "close"
                        and self.session == record["session_uuid"]
                    ):
                        self.session = None
                        self.images = {name: OrderedDict() for name in CAMERAS}
                    self.lock.notify_all()
            except (KeyError, ValueError, TypeError) as error:
                self.get_logger().error(f"Invalid session event: {error}")

        def request_callback(self, message):
            request = None
            try:
                request = json.loads(message.data)
                if request["protocol"] != PROTOCOL or len(request["request_id"]) != 32:
                    raise ValueError("Unknown request protocol/token")
                with self.lock:
                    if request["request_id"] in self.seen:
                        return
                    if self.session != request["session_uuid"]:
                        raise ValueError(
                            "Request/session mismatch; start the controller before the simulation"
                        )
                    if self.busy is not None:
                        raise ValueError("A previous inference is still running")
                    self.busy = request["request_id"]
                    self.seen.add(self.busy)
                self.pool.submit(self.execute, request)
            except (KeyError, ValueError, TypeError) as error:
                if request:
                    self.send_error(request, error)
                else:
                    self.get_logger().error(f"Invalid request JSON: {error}")

        def send_error(self, request, error):
            if self.closed:
                return
            record = {
                k: request[k]
                for k in ("protocol", "session_uuid", "request_id", "anchor_ns")
                if k in request
            }
            record.update(status="error", error=f"{type(error).__name__}: {error}")
            self.response.publish(String(data=json.dumps(record, allow_nan=False)))
            self.get_logger().error(record["error"])

        def execute(self, request):
            start = time.monotonic()
            try:
                history = build_history(request["ego_states"], request["anchor_ns"])
                observed_anchor = interpolated_state(
                    sorted(request["ego_states"], key=lambda s: s["stamp_ns"]),
                    request["anchor_ns"],
                )
                dynamic_speed = math.sqrt(
                    sum(v * v for v in observed_anchor["linear_velocity"])
                )
                nav = navigation(
                    request["route"],
                    request["anchor_ns"],
                    args.navigation_mode,
                    args.navigation_action,
                    args.navigation_text,
                )
                deadline = time.monotonic() + args.observation_timeout_s
                with self.lock:
                    while True:
                        if self.closed or self.session != request["session_uuid"]:
                            raise RuntimeError(
                                "Rollout changed before observation became ready"
                            )
                        try:
                            images = select_images(
                                self.images,
                                request["anchor_ns"],
                                round(args.image_tolerance_ms * 1e6),
                            )
                            break
                        except ValueError:
                            if time.monotonic() >= deadline:
                                raise
                            self.lock.wait(0.1)
                with tempfile.TemporaryDirectory(prefix="cosmos-flow-") as temporary:
                    frames = []
                    for index, (camera, offset, stamp, message) in enumerate(images):
                        if message.encoding not in {"rgb8", "bgr8"}:
                            raise ValueError(
                                f"Unsupported ROS image encoding {message.encoding}"
                            )
                        raw = "RGB" if message.encoding == "rgb8" else "BGR"
                        image = Image.frombytes(
                            "RGB",
                            (message.width, message.height),
                            bytes(message.data),
                            "raw",
                            raw,
                            message.step,
                            1,
                        )
                        path = Path(temporary) / f"{index:02d}.png"
                        image.save(path)
                        image.close()
                        frames.append(
                            {
                                "camera": camera,
                                "offset_ns": offset,
                                "actual_stamp_ns": stamp,
                                "path": str(path),
                            }
                        )
                    payload = {
                        "request_id": request["request_id"],
                        "images": frames,
                        "history": history,
                        "navigation": nav,
                        "seed": args.seed + request["sequence"],
                    }
                    model_navigation = {
                        key: nav[key] for key in ("action", "text", "quality_status")
                    }
                    self.get_logger().info(
                        f"[ego-history] request={request['sequence']} "
                        f"source={HISTORY_MOTION_SOURCE} "
                        f"pose_speed_mps={history['points'][-1]['speed']:.6f} "
                        f"raw_dynamic_speed_mps={dynamic_speed:.6f} "
                        "pose_acceleration_mps2="
                        f"{history['points'][-1]['longitudinal_acceleration']:.6f}"
                    )
                    self.get_logger().info(
                        f"[navigation-input] request={request['sequence']} "
                        f"t0_ns={request['anchor_ns']} source={nav['source']} "
                        "navigation="
                        + json.dumps(
                            model_navigation,
                            ensure_ascii=False,
                            sort_keys=True,
                            allow_nan=False,
                        )
                    )
                    route = request["route"]
                    if route is not None:
                        self.get_logger().info(
                            f"[navigation-route] request={request['sequence']} "
                            f"route_ref_ns={route['stamp_ns']} "
                            f"point_count={len(route['points'])} "
                            "source=current_drive_request frame=base_link"
                        )
                    output = self.worker.infer(payload, args.inference_timeout_s)
                with self.lock:
                    if self.closed or self.session != request["session_uuid"]:
                        self.get_logger().warning(
                            "Discarded completed inference from a closed rollout"
                        )
                        return
                    trajectory = self.trajectory(request, output)
                    self.busy = None
                    self.output.publish(trajectory)
                record = {
                    k: request[k]
                    for k in (
                        "session_uuid",
                        "request_id",
                        "sequence",
                        "anchor_ns",
                        "scene_id",
                    )
                }
                record.update(
                    status="ok",
                    wall_seconds=time.monotonic() - start,
                    navigation=nav,
                    history_motion_source=HISTORY_MOTION_SOURCE,
                    ego_history=history,
                    decoder_initial_speed_mps=history["points"][-1]["speed"],
                    raw_dynamic_speed_mps=dynamic_speed,
                    observed_anchor=observed_anchor,
                    route=request["route"],
                    input_image_stamps_ns=[f[2] for f in images],
                    seed=payload["seed"],
                    **output,
                )
                self.log.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                self.get_logger().info(
                    f"sim_ns={request['anchor_ns']} request={request['sequence']} "
                    f"inference={record['wall_seconds']:.3f}s; 30 future points"
                )
            except Exception as error:
                traceback.print_exc()
                self.send_error(request, error)
                self.log.write(
                    json.dumps(
                        {
                            "status": "error",
                            "request_id": request["request_id"],
                            "session_uuid": request["session_uuid"],
                            "sequence": request["sequence"],
                            "anchor_ns": request["anchor_ns"],
                            "scene_id": request["scene_id"],
                            "error": str(error),
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
            finally:
                with self.lock:
                    if self.busy == request["request_id"]:
                        self.busy = None
                    self.lock.notify_all()

        @staticmethod
        def stamp(message, ns):
            message.sec, message.nanosec = divmod(int(ns), 10**9)

        def trajectory(self, request, output):
            if not (
                len(output["trajectory"])
                == len(output["controls"])
                == len(output["speeds"])
                == 30
            ):
                raise ValueError("Expert output shape differs from 30x10Hz")
            result = EgoTrajectory()
            self.stamp(result.reference_stamp, request["anchor_ns"])
            result.pose_frame_id = result.dynamics_frame_id = "base_link"
            result.source = EgoTrajectory.SOURCE_MODEL_PLANNING
            result.producer = f"{POLICY}/{request['request_id']}"
            result.is_model_generated = True
            result.force_gt_active = False
            self.stamp(result.requested_duration, 3_000_000_000)
            self.stamp(result.actual_duration, 3_000_000_000)
            previous_yaw_rate = request["ego_states"][-1]["angular_velocity"][2]
            for i, (xyyaw, control, speed) in enumerate(
                zip(
                    output["trajectory"],
                    output["controls"],
                    output["speeds"],
                    strict=True,
                ),
                1,
            ):
                finite([*xyyaw, *control, speed])
                x, y, yaw = xyyaw
                acceleration, curvature = control
                point = TrajectoryPoint()
                self.stamp(point.stamp, request["anchor_ns"] + i * 100_000_000)
                self.stamp(point.time_from_reference, i * 100_000_000)
                point.pose.position.x, point.pose.position.y = x, y
                point.pose.orientation.z, point.pose.orientation.w = math.sin(
                    yaw / 2
                ), math.cos(yaw / 2)
                point.yaw, point.speed, point.yaw_rate = yaw, speed, speed * curvature
                point.yaw_acceleration = (point.yaw_rate - previous_yaw_rate) / 0.1
                point.linear_velocity.x, point.linear_velocity.y = speed * math.cos(
                    yaw
                ), speed * math.sin(yaw)
                lateral = speed * point.yaw_rate
                point.linear_acceleration.x = acceleration * math.cos(
                    yaw
                ) - lateral * math.sin(yaw)
                point.linear_acceleration.y = acceleration * math.sin(
                    yaw
                ) + lateral * math.cos(yaw)
                previous_yaw_rate = point.yaw_rate
                result.points.append(point)
            return result

        def close(self):
            with self.lock:
                self.closed = True
                self.lock.notify_all()
            self.worker.close()
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.log.close()

    node = None
    try:
        node = Planner()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--model-python", type=Path, default=DEFAULT_TRAINING / ".venv/bin/python"
    )
    parser.add_argument("--export-model", action="store_true")
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--expert-checkpoint", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-model", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--navigation-mode",
        choices=("route_heading", "unknown"),
        default="route_heading",
    )
    parser.add_argument(
        "--navigation-action", choices=("straight", "left", "right", "unknown")
    )
    parser.add_argument("--navigation-text")
    parser.add_argument("--request-topic", default="/alpasim/sft/request")
    parser.add_argument("--response-topic", default="/alpasim/sft/response")
    parser.add_argument("--session-topic", default="/alpasim/sft/session")
    parser.add_argument("--output-topic", default="/alpasim/planning/ego/trajectory")
    parser.add_argument("--worker-start-timeout-s", type=float, default=180.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--inference-timeout-s", type=float, default=120.0)
    parser.add_argument("--image-tolerance-ms", type=float, default=40.0)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_WORKSPACE
        / "runs"
        / f"{POLICY}-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    args, ros_args = parser.parse_known_args(argv)
    if args.export_model:
        export_model(
            args.training_root,
            args.model_root,
            args.expert_checkpoint,
            args.stage1_checkpoint,
        )
        return 0
    if args.sampling_steps is not None and args.sampling_steps <= 0:
        parser.error("sampling-steps must be positive")
    if args.navigation_text and args.navigation_action is None:
        parser.error("navigation-text requires navigation-action")
    if not math.isfinite(args.image_tolerance_ms) or args.image_tolerance_ms < 0:
        parser.error("image-tolerance-ms must be nonnegative and finite")
    for value in (
        args.worker_start_timeout_s,
        args.observation_timeout_s,
        args.inference_timeout_s,
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error("Timeouts must be positive and finite")
    if args.worker or args.check_model:
        return worker_main(args)
    ros_main(args, ros_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
