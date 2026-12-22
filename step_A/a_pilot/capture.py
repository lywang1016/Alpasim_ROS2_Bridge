"""Process-local passive measurements for the single rollout overlay."""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def _dir():
    p = Path(os.environ["A_TRACE_DIR"])
    if not p.is_absolute() or not p.is_dir():
        raise RuntimeError("A_TRACE_DIR must be an absolute mounted directory")
    return p


def _append(source, row):
    line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with (_dir() / f"{source}-{os.getpid()}.jsonl").open("ab", buffering=0) as f:
        if f.write(line) != len(line):
            raise OSError("Short trace write")


def model_loaded(model, device):
    """Record the snapshot resolved by the loaded SDK, not the requested branch name."""
    import torch
    import alpamayo2_edge.models.alpamayo2_edge as sdk

    snapshot = Path(model.config._name_or_path).resolve(strict=True)
    if snapshot.name == "model":
        snapshot = snapshot.parent
    with (_dir() / "model-loaded.json").open("x") as f:
        json.dump(dict(
            revision=snapshot.name if snapshot.parent.name == "snapshots" else None,
            sdk_sha256=hashlib.sha256(Path(sdk.__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__, cuda=torch.version.cuda,
            device=str(device), gpu=torch.cuda.get_device_name(device),
            model_dtype=str(next(model.parameters()).dtype),
        ), f)


class ModelTimer:
    """Measure the original SDK call with current-stream events and a synchronized wall clock."""
    def __init__(self, device=None):
        self.device = device
        self.rng = {}
        self.stream_ok = None
        self.stream_id = None

    def __enter__(self):
        if self.device is not None:
            import torch
            self.cuda = torch.cuda
            self.stream = self.cuda.current_stream(self.device)
            self.stream_id = self.stream.cuda_stream
            self.rng = dict(cpu_rng=torch.get_rng_state().numpy().copy(),
                            cuda_rng=self.cuda.get_rng_state(self.device).numpy().copy())
            self.start = self.cuda.Event(enable_timing=True)
            self.stop = self.cuda.Event(enable_timing=True)
            self.cuda.synchronize(self.device)
            self.start.record(self.stream)
        self.t0 = time.perf_counter_ns()
        return self

    def __exit__(self, typ, value, tb):
        if typ is not None:
            return False
        self.gpu_ms = None
        self.peak_bytes = None
        if self.device is not None:
            self.stream_ok = self.cuda.current_stream(self.device) == self.stream
            self.stop.record(self.stream)
            self.cuda.synchronize(self.device)
        self.end = time.perf_counter_ns()
        self.ms = (self.end-self.t0)/1e6
        if self.device is not None:
            if self.stream_ok:
                self.gpu_ms = self.start.elapsed_time(self.stop)
            self.peak_bytes = int(self.cuda.max_memory_allocated(self.device))
        return False


def _array(v):
    if hasattr(v, "detach"):
        return v.detach().float().cpu().numpy()
    return np.asarray(v)


def save_prediction(t0_us, xyz, rotations, selected_index, image_us, camera_ids,
                    timer, *, inference_count, seed=None, previous_id=None, fallback=None,
                    previous=None, deterministic=False, original_dtypes=None):
    """Persist the same two float32 arrays used by Edge and their source dtypes."""
    start = time.perf_counter_ns()
    t = int(t0_us)
    xyz, rot = _array(xyz), _array(rotations)
    if (xyz.shape != (6,64,3) or rot.shape != (6,64,3,3)
            or not np.isfinite(xyz).all() or not np.isfinite(rot).all()
            or not 0 <= int(selected_index) < 6):
        raise ValueError("Unexpected Edge SDK output or selection")
    stamps = np.asarray(image_us,dtype=np.int64).reshape(-1)
    cams = np.asarray(camera_ids,dtype=str).reshape(-1)
    if stamps.shape != (22,) or cams.shape != (22,) or np.any(stamps>t):
        raise ValueError("Expected actual timestamps and IDs for 22 observations")
    payload = dict(xyz=xyz,rot=rot,image_us=stamps,camera_ids=cams)
    if previous is not None:
        payload.update(previous_t=previous.timestamps_us,previous_xyz=previous.positions,
                       previous_q=previous.quaternions)
    measured = isinstance(timer, ModelTimer)
    if measured:
        payload.update(timer.rng)
    with (_dir()/f"sdk_{t}.npz").open("xb") as f:
        np.savez(f, **payload)
    _append("model",dict(t0_us=t, index=int(selected_index), model_ms=timer.ms,
        gpu_ms=timer.gpu_ms, peak_bytes=timer.peak_bytes, save_ms=(time.perf_counter_ns()-start)/1e6,
        inference_count=int(inference_count), seed=seed, previous_id=previous_id, fallback=fallback,
        original_dtypes=original_dtypes or [str(xyz.dtype), str(rot.dtype)],
        stream_id=timer.stream_id if measured else None, stream_same=timer.stream_ok if measured else None,
        model_start_ns=timer.t0 if measured else None, model_end_ns=timer.end if measured else None,
        deterministic=bool(deterministic)))


def log_step(t0_us, kind, start_ns, *, timeout=False, fallback=False, end_ns=None, error=None):
    if kind not in ("driver_rpc","driver_service","controller_rpc"):
        raise ValueError("Unexpected timing boundary")
    end = time.perf_counter_ns() if end_ns is None else int(end_ns)
    _append(kind,dict(t0_us=int(t0_us), ms=(end-int(start_ns))/1e6,
                      start_ns=int(start_ns),end_ns=end,timeout=bool(timeout),
                      fallback=bool(fallback),error=error))


@contextmanager
def step_clock(t0_us, kind):
    status = dict(timeout=False, fallback=False, error=None)
    start = time.perf_counter_ns()
    try:
        yield status
    except BaseException as exc:
        import grpc
        status["error"] = type(exc).__name__
        status["timeout"] = isinstance(exc, TimeoutError) or (
            isinstance(exc, grpc.RpcError) and exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED)
        raise
    finally:
        log_step(t0_us, kind, start, end_ns=time.perf_counter_ns(), **status)


def time_driver_call(func):
    @wraps(func)
    def timed(service, request, context):
        with step_clock(request.time_now_us, "driver_service") as status:
            result = func(service, request, context)
            status["fallback"] = not result.trajectory.poses
            return result
    return timed

def input_diagnostics(t0_us, sample, start, prepared, processed, moved, sdk_start, sdk_end, selected):
    """Fingerprint the CPU sample after selection. Preserve the SDK timing interval."""
    stamps = (start, prepared, processed, moved, sdk_start, sdk_end, selected)
    names = ("prepare_sample_ms", "process_ms", "to_device_ms", "pre_sdk_ms",
             "sdk_ms", "decode_select_ms")
    durations = {key: (b-a)/1e6 for key, a, b in zip(names, stamps[:-1], stamps[1:])}
    digests = {}
    for key in ("image_frames", "ego_history_xyz", "ego_history_rot",
                "camera_indices", "absolute_timestamps", "nav_text"):
        value = sample[key]
        if key == "nav_text":
            raw = json.dumps(value, ensure_ascii=False).encode()
        else:
            if hasattr(value, "detach"):
                value = value.detach().cpu()
                if str(value.dtype) == "torch.bfloat16":
                    value = value.float()
                value = value.numpy()
            raw = memoryview(np.ascontiguousarray(value)).cast("B")
        digests[key] = hashlib.sha256(raw).hexdigest()
    _append("inputs", dict(t0_us=int(t0_us), **durations, hashes=digests,
                           hash_ms=(time.perf_counter_ns()-selected)/1e6))
