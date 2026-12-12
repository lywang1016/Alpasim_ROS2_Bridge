"""Persistent private-environment Alpamayo 2 Edge inference worker."""

import argparse
import json
import os
import socket
import sys
import traceback
from pathlib import Path

import numpy as np


def choose_candidate(xyz):
    """Return an actual candidate minimising mean pairwise XY displacement."""
    if len(xyz) == 1:
        return 0
    xy = xyz[..., :2].astype(np.float64)
    displacement = xy[:, None] - xy[None, :]
    scores = np.linalg.norm(displacement, axis=-1).mean(axis=(1, 2))
    return int(np.argmin(scores))


def prepare_sample(arrays, request):
    import torch
    from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample

    if "rgb" in arrays:
        frames = (
            torch.from_numpy(arrays["rgb"])
            .permute(0, 3, 1, 2)
            .contiguous()
            .unsqueeze(1)
        )
    else:
        from torchvision.transforms.functional import InterpolationMode, resize

        images = []
        for i in range(len(arrays["ids"])):
            frame = torch.from_numpy(arrays[f"frame_{i}"]).permute(2, 0, 1)
            if images and frame.shape != images[0].shape:
                frame = resize(
                    frame,
                    list(images[0].shape[1:]),
                    interpolation=InterpolationMode.BICUBIC,
                )
            images.append(frame)
        frames = torch.stack(images).unsqueeze(1).contiguous()
    sample = {
        "image_frames": frames,
        "camera_indices": torch.from_numpy(arrays["ids"]),
        "absolute_timestamps": torch.from_numpy(arrays["us"]),
        "ego_history_xyz": torch.from_numpy(arrays["xyz"]).float().unsqueeze(0),
        "ego_history_rot": torch.from_numpy(arrays["rot"]).float().unsqueeze(0),
        "nav_text": [request["navigation"]],
        "camera_pixel_bounds": dict(CAMERA_PIXEL_BOUNDS),
        "min_pixels": 163840,
        "max_pixels": 196608,
        "input_profile": "camera_subsampled",
        "history_num_steps": 20,
        "t0_us": request["t0_us"],
        "clip_id": request["scene_id"].removeprefix("clipgt-"),
        "provenance": {"source": "alpasim_ros2", "scene_id": request["scene_id"]},
    }
    validate_sample(sample)
    return sample


class Edge:
    def __init__(self, checkpoint):
        import alpamayo2_edge
        import torch
        from alpamayo2_edge.checkpoint import load_model

        if (
            not Path(alpamayo2_edge.__file__)
            .resolve()
            .is_relative_to(Path(sys.prefix).resolve())
        ):
            raise RuntimeError(
                f"Edge SDK is outside the worker environment: {alpamayo2_edge.__file__}"
            )
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Edge requires a CUDA GPU with BF16 support; check nvidia-smi."
            )
        self.model, _ = load_model(
            str(checkpoint),
            device="cuda",
            dtype="bfloat16",
            attn_implementation="sdpa",
            local_files_only=True,
        )
        self.model.eval()
        self.device_name = torch.cuda.get_device_name(0)

    def run(self, arrays, request):
        import torch
        from alpamayo2_edge.helper import prepare_model_inputs, to_device
        from alpamayo2_edge.inference import predict, validate_predictions

        sample = prepare_sample(arrays, request)
        prepared = to_device(
            prepare_model_inputs(sample, self.model.config, self.model.tokenizer),
            device="cuda",
        )
        k = request["candidates"]
        if request.get("official_sampling"):
            if k not in (1, 6):
                raise ValueError(f"Unsupported Edge candidate count {k}")
            if request.get("seed") is not None:
                torch.manual_seed(request["seed"])
                torch.cuda.manual_seed_all(request["seed"])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, rot, _, extra = self.model.sample_trajectories_from_data(
                    prepared,
                    num_traj_sets=1,
                    num_traj_samples=k,
                    max_generation_length=512,
                    diffusion_kwargs={"inference_step": 10},
                    return_extra=True,
                )
            validate_predictions(xyz, rot, 1, k)
            xyz = xyz[0, 0].detach().float().cpu().numpy()
            rot = rot[0, 0].detach().float().cpu().numpy()
            cot = [
                str(extra["cot"][0, 0, j]) if "cot" in extra else None for j in range(k)
            ]
            if k == 1:
                return {
                    "xyz": xyz[0].tolist(),
                    "rot": rot[0].tolist(),
                    "selected": 0,
                    "candidates": 1,
                    "cot": cot,
                }
            return {
                "candidate_xyz": xyz.tolist(),
                "cot": cot,
                "candidate_rot": rot.tolist(),
                "candidates": k,
            }

        # Preserve the wire contract of archived offline replay scripts.
        settings = dict(
            seed=request["seed"],
            top_p=0.98,
            top_k=None,
            temperature=0.6,
            num_traj_sets=1,
            num_traj_samples=k,
            max_generation_length=256,
            diffusion_kwargs={"inference_step": 10},
        )
        with torch.inference_mode():
            xyz, rot, _ = predict(self.model, prepared, settings, "cuda")
            validate_predictions(xyz, rot, 1, k)
        xyz = xyz[0, 0].detach().float().cpu().numpy()
        i = choose_candidate(xyz)
        return {
            "xyz": xyz[i].tolist(),
            "rot": rot[0, 0, i].detach().float().cpu().tolist(),
            "selected": i,
            "candidates": k,
        }


def smoke(model, candidates=6):
    us, ids = [], []
    for i in (0, 1, 2, 3, 5, 6):
        offsets = [-20, -10, -5, -1, 0] if i in (1, 6) else [-10, -1, 0]
        ids.extend([i] * len(offsets))
        us.extend([2_000_000 + tick * 100_000 for tick in offsets])
    arrays = dict(
        rgb=np.full((22, 480, 854, 3), 100, np.uint8),
        ids=np.array(ids, np.int64),
        us=np.array(us, np.int64),
        xyz=np.zeros((20, 3), np.float32),
        rot=np.tile(np.eye(3, dtype=np.float32), (20, 1, 1)),
    )
    request = dict(
        scene_id="00000000-0000-0000-0000-000000000000",
        t0_us=2_000_000,
        navigation="Continue straight",
        seed=None,
        candidates=candidates,
        official_sampling=True,
    )
    result = model.run(arrays, request)
    points = result["xyz"] if candidates == 1 else result["candidate_xyz"][0]
    print(
        f"GPU_FORWARD_OK device={model.device_name} frames=22 poses=20 "
        f"candidates={result['candidates']} future_points={len(points)}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fd", type=int)
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidates", type=int, choices=(1, 6), default=6)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.use_deterministic_algorithms(True)
    checkpoint = args.checkpoint.expanduser().resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.smoke:
        smoke(Edge(checkpoint), args.candidates)
        return
    # A dedicated socket keeps native libraries' stdout/stderr out of the JSON protocol.
    with socket.socket(fileno=args.fd) as sock, sock.makefile("rwb") as stream:

        def send(payload):
            stream.write(json.dumps(payload, allow_nan=False).encode() + b"\n")
            stream.flush()

        try:
            model = Edge(checkpoint)
            send(dict(state="ready", gpu=model.device_name, checkpoint=str(checkpoint)))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send(dict(state="error", error=str(exc)))
            return 1
        for line in stream:
            req = json.loads(line)
            try:
                with np.load(req["input"], allow_pickle=False) as arrays:
                    result = model.run(arrays, req)
                send(dict(state="ok", request_id=req["request_id"], **result))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                send(
                    dict(
                        state="error",
                        request_id=req["request_id"],
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
