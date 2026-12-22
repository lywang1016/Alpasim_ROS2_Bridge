"""Machine-local resources. Doctor never fetches or repairs a missing dependency."""

import csv
import importlib.metadata as packages
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
from a_pilot.common import require, digest, one
from experiment import COMMON, IMAGES, LOCK, ROOT, REV, SNAPSHOT, inventory, pin
from tools.check_inputs import check_native, check_nav, check_weights
from tools.check_storage import inspect

RENDER_DIGEST = "sha256:cec2374b07e7f48d08cb7dafd7ec296a0b3dafabc46aa8e96b1564842021776d"
RENDER_REF = IMAGES["renderer"].split(":")[0] + "@" + RENDER_DIGEST
LFS = "data/nav/v5_anonymized/**,data/scenes/ego_textures/**,data/ego-hood-transforms/**,data/nre-artifacts/ego-hoods/**"


def config(path):
    with open(path, "rb") as f:
        data = tomllib.load(f)
    for group, names in [("host", ["native", "hf_home"]), ("storage", ["mount", "usdz", "archive"])]:
        for name in names:
            p = Path(data[group][name])
            require(
                p.is_absolute() and p == p.resolve() and re.fullmatch(r"[/\w.-]+", str(p)),
                "Configure canonical absolute paths without whitespace or shell symbols: " + name,
            )
            require(
                p != Path("/") and ROOT.parent not in (p, *p.parents), "Paths must be outside Bridge"
            )
            data[group][name] = p
    gpu = data["host"]["gpu"]
    require(
        isinstance(gpu, str) and re.fullmatch(r"(\d+|GPU-[a-fA-F0-9-]{36})", gpu),
        "Choose one GPU index or UUID",
    )
    roots = [
        data["host"]["native"],
        data["host"]["hf_home"],
        data["storage"]["archive"],
        data["storage"]["usdz"],
    ]
    require(
        all(
            x != y and x not in y.parents and y not in x.parents
            for i, x in enumerate(roots)
            for y in roots[:i]
        ),
        "Separate source, model cache, assets and output trees",
    )
    return data


def output(*args):
    return subprocess.check_output(args, text=True, timeout=60).strip()


def device(gpu):
    keys = "uuid,name,driver_version,memory.total,memory.free,compute_cap"
    line = output("nvidia-smi", "--id=" + gpu, "--query-gpu=" + keys, "--format=csv,noheader,nounits")
    values = one(csv.reader(line.splitlines(), skipinitialspace=True), "selected GPU")
    info = dict(zip(keys.split(","), values, strict=True))
    require(info["uuid"].startswith("GPU-"), "Missing GPU UUID")
    busy = output(
        "nvidia-smi", "--id=" + info["uuid"], "--query-compute-apps=pid", "--format=csv,noheader"
    )
    require(not busy and int(info["memory.free"]) >= 21000, "Selected GPU busy or <21000 MiB free")
    return info


def images():
    result = {}
    for name, tag in IMAGES.items():
        x = json.loads(output("docker", "image", "inspect", "-f", "{{json .}}", tag))
        expected = COMMON["images"]["renderer-0" if name == "renderer" else "driver-0"]
        require(x["Id"] == expected, "Image ID mismatch: " + tag)
        repos = x["RepoDigests"] or []
        if name == "renderer":
            registry = [r for r in repos if r.startswith("nvcr.io/nvidia/nre/nurec-ga@")]
            require(not registry or RENDER_REF in registry, "Renderer registry digest differs")
        result[name] = dict(
            tag=tag, image_id=x["Id"], registry_match=RENDER_REF in repos if name == "renderer" else None
        )
    return result


def container_test(uuid):
    results = {}
    for key, tag in IMAGES.items():
        cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--gpus", "device=" + uuid]
        observed = output(
            *cmd, "--entrypoint", "nvidia-smi", tag, "--query-gpu=uuid", "--format=csv,noheader"
        )
        require(observed == uuid, "Incorrect GPU inside " + tag)
        results[key] = observed
    code = (
        "import torch; assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(including_emulation=False); "
        "x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16); assert (x@x)[0,0].item()==16; "
        "print(torch.__version__,torch.version.cuda)"
    )
    actual = output(
        *cmd, "--entrypoint", "uv", IMAGES["base"], "run", "--offline", "--no-sync", "python", "-c", code
    )
    require(
        actual == COMMON["model"]["torch_version"] + " " + COMMON["model"]["cuda"],
        "Container Torch/CUDA drift",
    )
    results["torch_cuda"] = actual
    return results


def dependencies(repo):
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    import utils_rs

    require(
        Path(sys.prefix) == repo / ".venv" and LogEntry.DESCRIPTOR and utils_rs.__file__,
        "Wrong Python or gRPC",
    )
    versions = {k: packages.version(k) for k in LOCK["home_packages"]}
    drift = {
        k: (LOCK["home_packages"][k], v) for k, v in versions.items() if v != LOCK["home_packages"][k]
    }
    require(not drift, "Python package differences " + str(drift))
    sdk = packages.distribution("alpamayo2-edge")
    commit = json.loads(sdk.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    sha = digest(sdk.locate_file("alpamayo2_edge/models/alpamayo2_edge.py"))
    require(commit == LOCK["model_sdk_commit"] and sha == COMMON["model"]["sdk_sha256"], "SDK mismatch")
    require(platform.python_version() == LOCK["home_tools"]["python"], "Unexpected interpreter version")
    return dict(python=platform.python_version(), packages=versions, sdk=commit, sdk_sha256=sha)


def hoods(repo):
    import yaml
    import PIL.Image

    with (repo / "data/scenes/ego_textures/public_carline.yaml").open() as f:
        carlines = yaml.safe_load(f)
    ids = set().union(*inventory())
    textures = set()
    for scene in ids:
        c = carlines[scene]
        for camera in c["camera_logical_ids"]:
            textures.add(repo / "data/nre-artifacts/ego-hoods" / c["rig_config_id"] / (camera + ".png"))
    for p in textures:
        with PIL.Image.open(p) as image:
            image.verify()
    return dict(scenes=len(ids), textures=len(textures), sha=pin(sorted(digest(p) for p in textures)))


def weights(hf):
    folder = hf / SNAPSHOT
    for name in LOCK["model_snapshot"]:
        p = folder / name
        require(
            p.resolve(strict=True).is_relative_to(hf)
            and (not p.is_symlink() or not Path(os.readlink(p)).is_absolute()),
            "Unportable model link: " + name,
        )
    check_weights(folder, LOCK)
    return REV


def child_env(hf):
    return dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        HF_HOME=str(hf),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        UV_NO_SYNC="1",
        UV_OFFLINE="1",
    )


def native_python(host):
    binary = host["native"] / ".venv/bin/python"
    require(binary.is_file(), "Missing native environment. Run explicit bootstrap --env")
    return binary


def doctor(data, probe=False, container=False):
    host = data["host"]
    repo = host["native"]
    result = {}
    failed = []

    def test(label, fn):
        try:
            result[label] = fn()
            print(
                "OK",
                label,
                result[label] if label not in ("SDK", "hooks") else pin(result[label]),
                flush=True,
            )
        except (
            OSError,
            ImportError,
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
            KeyError,
            TypeError,
        ) as e:
            print("BLOCK", label, str(e), flush=True)
            failed.append(label)

    def bridge():
        base = ROOT.parent
        commit = output("git", "-C", base, "rev-parse", "HEAD")
        require(
            not output(
                "git", "-C", base, "--no-optional-locks", "status", "--porcelain", "--", "step_A"
            ),
            "Uncommitted changes under step_A",
        )
        return commit

    test("Bridge", bridge)
    test("native", lambda: check_native(repo, LOCK))
    test("V5", lambda: check_nav(repo, LOCK))
    test("model", lambda: weights(host["hf_home"]))
    test("mount+quota", lambda: inspect(data["storage"], probe))
    test("GPU", lambda: device(host["gpu"]))
    test("images", images)

    def tools():
        runtimes = json.loads(output("docker", "info", "--format", "{{json .Runtimes}}"))
        require("nvidia" in runtimes, "NVIDIA container runtime unavailable")
        require("CUDA_VISIBLE_DEVICES" not in os.environ, "Unset CUDA_VISIBLE_DEVICES for local Wizard")
        return {
            " ".join(args): output(*args).splitlines()[0]
            for args in (
                ["docker", "version", "--format", "{{.Server.Version}}"],
                ["docker", "compose", "version"],
                ["git", "--version"],
                ["git", "lfs", "version"],
                ["uv", "--version"],
                ["patch", "--version"],
            )
        }

    test("tools", tools)

    def worker(kind):
        return json.loads(
            subprocess.check_output(
                [native_python(host), "-B", ROOT / "environment.py", kind],
                env=child_env(host["hf_home"]),
                cwd=repo,
                text=True,
            ).splitlines()[-1]
        )

    for name in ["SDK", "hoods", "hooks"]:
        test(name, lambda: worker(name))
    if container and {"images", "GPU", "tools"} <= result.keys():
        test("container", lambda: container_test(result["GPU"]["uuid"]))
    else:
        print("未测 container GPU/BF16")
    if not probe:
        print("未测 persistent write/rename/reopen")
    require(not failed, "Resolve checks before execution: " + ", ".join(failed))
    result["software"] = pin(
        {k: result[k] for k in ("SDK", "tools", "hoods", "hooks")}
        | dict(
            images=COMMON["images"],
            model=REV,
            source=LOCK["native_commit"],
            driver=result["GPU"]["driver_version"],
            device=result["GPU"]["name"],
        )
    )
    return result


def bootstrap(args, data):
    h = data["host"]
    repo = h["native"]
    hf = h["hf_home"]

    def run(*cmd, cwd=repo):
        subprocess.run(cmd, cwd=cwd, check=True, env=dict(os.environ, HF_HOME=str(hf)))

    require(
        any([args.clone, args.lfs, args.env, args.model, args.pull_renderer, args.load_images]),
        "Choose an explicit provisioning action",
    )
    if args.clone:
        run(sys.executable, "-B", ROOT / "tools/native_checkout.py", "--path", repo, "--clone", cwd=ROOT)
    check_native(repo, LOCK)
    if args.lfs:
        run("git", "lfs", "pull", "--include=" + LFS, "--exclude=")
        check_nav(repo, LOCK)
    if args.env:
        run(
            "uv",
            "sync",
            "--locked",
            "--python",
            LOCK["home_tools"]["python"],
            "--extra",
            "all",
            "--extra",
            "transfuser",
        )
        run("uv", "run", "--no-sync", "compile-protos", cwd=repo / "src/grpc")
        run("uv", "pip", "install", "--no-deps", "-e", "src/utils_rs")
        run("uv", "run", "--no-sync", "python", "third_party/alpamayo-transformers5/apply_patches.py")
        run(native_python(h), "-B", ROOT / "environment.py", "SDK")
    if args.model:
        run(
            native_python(h),
            "-B",
            "-c",
            "from huggingface_hub import snapshot_download; import sys; "
            "snapshot_download(sys.argv[1],revision=sys.argv[2],cache_dir=sys.argv[3])",
            LOCK["model_repo"],
            REV,
            hf / "hub",
        )
        weights(hf)
    if args.load_images:
        require(
            re.fullmatch("[a-f0-9]{64}", args.sha256 or "") and digest(args.load_images) == args.sha256,
            "Supply independently verified archive SHA-256",
        )
        run("docker", "image", "load", "-i", args.load_images)
    if args.pull_renderer:
        run("docker", "pull", RENDER_REF)
        require(
            output("docker", "image", "inspect", "-f", "{{.Id}}", RENDER_REF)
            == COMMON["images"]["renderer-0"],
            "Registry image differs, retain local tag",
        )
        run("docker", "image", "tag", RENDER_REF, IMAGES["renderer"])
    if args.pull_renderer or args.load_images:
        print(images())


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "hooks":
        from native_run import overlay

        with tempfile.TemporaryDirectory() as d:
            print(json.dumps(overlay(Path.cwd(), Path(d) / "overlay")))
    elif action in ("SDK", "hoods"):
        print(json.dumps({"SDK": dependencies, "hoods": hoods}[action](Path.cwd())))
    else:
        sys.exit("Unknown diagnostic")
