"""Machine-specific setup. Credentials stay in the user's existing stores."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import environment as env
from release import (
    FORMAL,
    HERE,
    LOCK,
    ROOT,
    SMOKE,
    SPEC,
    check_sources,
    clean,
    pin,
    require,
)
from tools.check_inputs import check_native, check_nav
from tools.check_storage import inspect

LOCAL = HERE / "machine.local.toml"


@contextmanager
def exclusive(file):
    with file.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Active owner, do not start another scheduler") from None
        yield


def configure(path):
    if not path.exists():
        require(
            sys.stdin.isatty(),
            "Copy experiments/machine.example.toml to machine.local.toml and fill in paths",
        )

        def ask(name, default=""):
            return input(f"{name} [{default}] ").strip() or default

        mount = Path(ask("NAS 挂载点")).resolve(strict=True)
        require(mount.is_mount() and mount != Path("/"), "NAS is not mounted")
        src = env.output("findmnt", "-n", "-T", mount, "-o", "SOURCE")
        values = {
            "host": {
                "native": ask("官方仓目录", str(ROOT.parent / "alpasim_official_edge")),
                "hf_home": ask(
                    "HF_HOME",
                    os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")),
                ),
                "gpu": ask("GPU", "0"),
            },
            "storage": {
                "mount": str(mount),
                "source": src,
                "usdz": ask("USDZ", str(mount / "usdzs")),
                "archive": ask("完整结果目录", str(mount / "AE01")),
                "quota": ask("配额 user 或已核实有效额度的 statvfs", "user"),
                "min_free_gib": int(ask("保留空间 GiB", "40")),
            },
        }
        with path.open("x") as f:
            for key, table in values.items():
                print(f"[{key}]", file=f)
                for name, value in table.items():
                    print(name, "=", json.dumps(value), file=f)
    return env.config(path)


def storage(cfg):
    store = cfg["storage"]
    mount = store["mount"]
    require(
        mount.is_mount()
        and mount != Path("/")
        and env.output("findmnt", "-n", "-T", mount, "-o", "SOURCE") == store["source"],
        "Check NAS mount and source before mkdir",
    )
    for k in ("archive", "usdz"):
        require(mount in store[k].parents, "Directory outside NAS")
        store[k].mkdir(parents=True, exist_ok=True)
    return inspect(store, True)


def provision(cfg):
    host = cfg["host"]
    repo = host["native"]
    missing = not (repo / ".git").exists()
    if missing:
        require(
            not repo.exists(),
            "Select an empty native destination that does not yet exist",
        )
    nav = repo / "data/nav/v5_anonymized"
    routes = list(nav.glob("route_indices_*.json"))
    snapshot = host["hf_home"] / env.SNAPSHOT
    actions = argparse.Namespace(
        clone=missing,
        lfs=missing or len(routes) < 256 or any(p.stat().st_size < 200 for p in routes),
        env=not (repo / ".venv/bin/python").exists(),
        model=any(not (snapshot / name).is_file() for name in LOCK["model_snapshot"]),
        pull_renderer=subprocess.run(
            ["docker", "image", "inspect", env.IMAGES["renderer"]], capture_output=True
        ).returncode
        != 0,
        load_images=None,
    )
    if any(vars(actions).values()):
        env.bootstrap(actions, cfg)
    if subprocess.run(
        ["docker", "image", "inspect", env.IMAGES["base"]], capture_output=True
    ).returncode:
        raise RuntimeError(
            "Import the verified alpasim-base image with docker load. Expected "
            + SPEC["home_image_reference"]["driver-0"]
        )


def verify_storage(cfg, info):
    root = cfg["storage"]["archive"]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / "lock"
        with exclusive(p):
            with p.open("a+b") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("No lock exclusion on NAS")
            token = os.urandom(32).hex()
            p.write_text(token)
            got = env.output(
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "-v",
                tmp + ":/verify:rw",
                "--entrypoint",
                "sh",
                env.IMAGES["base"],
                "-c",
                "cat /verify/lock && cp /verify/lock /verify/return",
            )
            require(
                got == token == (Path(tmp) / "return").read_text(),
                "NAS Docker readback",
            )
    inspect(cfg["storage"], expected_id=info["mount_id"])


def model_check(host):
    # Release the host model before native startup and never allocate a CUDA model here.
    audit = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                HERE / "model_audit.py",
                host["hf_home"] / env.SNAPSHOT,
            ],
            env=dict(
                os.environ,
                HF_HOME=str(host["hf_home"]),
                HF_HUB_OFFLINE="1",
                CUDA_VISIBLE_DEVICES="",
                HF_HUB_DISABLE_PROGRESS_BARS="1",
            ),
            text=True,
        )
    )
    require(
        audit == json.loads((HERE / "contract/parameters.json").read_text()),
        "Edge parameters changed",
    )
    return audit


def attention_check(gpu):
    code = """import json,torch
import torch.nn.functional as F
x=torch.ones((1,4,32,64),device='cuda',dtype=torch.bfloat16)
y=F.scaled_dot_product_attention(x,x,x,is_causal=True)
torch.cuda.synchronize()
assert y.dtype==x.dtype and torch.allclose(x,y,atol=0.01)
print(json.dumps(dict(arch_list=torch.cuda.get_arch_list(), capability=torch.cuda.get_device_capability(),
                      attention='BF16 causal SDPA OK')))"""
    report = json.loads(
        env.output(
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--gpus",
            "device=" + gpu["uuid"],
            "--entrypoint",
            "uv",
            env.IMAGES["base"],
            "run",
            "--offline",
            "--no-sync",
            "python",
            "-c",
            code,
        )
    )
    require(
        ".".join(map(str, report["capability"])) == gpu["compute_cap"],
        "CUDA capability mismatch",
    )
    return report


def doctor(cfg, stage, modes):
    import native_run
    import yaml
    from a_pilot.common import digest
    from deploy import probe
    from PIL import Image

    check_sources()
    sha = clean()
    store = storage(cfg)
    host = cfg["host"]
    repo = host["native"]
    require(
        env.output("git", "-C", repo, "remote", "get-url", "origin")
        == LOCK["native_origin"],
        "native origin mismatch",
    )
    require(
        "CUDA_VISIBLE_DEVICES" not in os.environ,
        "Unset CUDA_VISIBLE_DEVICES before Wizard",
    )
    check_native(repo, LOCK)
    check_nav(repo, LOCK)
    deps = env.dependencies(repo)
    images = env.images()
    gpu = env.device(host["gpu"])
    container = env.container_test(gpu["uuid"])
    container["sdpa"] = attention_check(gpu)
    verify_storage(cfg, store)
    print("BF16, Docker mount and lock verified", gpu["name"], flush=True)
    weights = env.weights(host["hf_home"])
    parameters = model_check(host)
    hoods = repo / "data/nre-artifacts/ego-hoods"
    carlines = yaml.safe_load(
        (repo / "data/scenes/ego_textures/public_carline.yaml").read_text()
    )
    textures = set()
    for row in FORMAL + SMOKE:
        car = carlines[row["scene_id"]]
        for cam in car["camera_logical_ids"]:
            textures.add(hoods / car["rig_config_id"] / (cam + ".png"))
    for file in textures:
        with Image.open(file) as im:
            im.verify()
    tools = {
        k: env.output(*k.split()).splitlines()[0]
        for k in (
            "docker version --format {{.Server.Version}}",
            "docker compose version",
            "git lfs version",
            "g++ --version",
            "patch --version",
            "uv --version",
        )
    }
    hooks = native_run.overlay(repo, stage / "hooks")
    bundles = {mode: probe(stage, repo, mode) for mode in modes if mode != "A"}
    software = pin(
        dict(
            deps=deps,
            tools=tools,
            images=images,
            device=gpu["name"],
            driver=gpu["driver_version"],
            model=weights,
            hoods=pin(sorted(digest(f) for f in textures)),
            hooks=hooks,
            libs={k: v["bundle"] for k, v in bundles.items()},
        )
    )
    return dict(
        bridge=sha,
        source=SPEC["native_commit"],
        storage=store,
        tools=tools,
        dependencies=deps,
        model=weights,
        parameters=parameters,
        images=images,
        gpu=gpu,
        container=container,
        hooks=hooks,
        hoods=len(textures),
        bundles=bundles,
        software=software,
    )


def smoke_groups(config_file):
    """Keep independent development groups running after an incomplete result."""
    partial = []
    for group in "ABCDE":
        result = subprocess.run(
            ["bash", HERE / "run_full.sh", group, "--smoke", "--config", config_file]
        )
        if result.returncode == 2:
            partial.append(group)
        else:
            result.check_returncode()
    if partial:
        print("SMOKE incomplete groups", *partial, file=sys.stderr, flush=True)
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=LOCAL)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.worker:
        cfg = configure(args.config)
        os.environ["HF_HOME"] = str(cfg["host"]["hf_home"])
        storage(cfg)
        if not args.check:
            provision(cfg)
        os.execv(
            env.native_python(cfg["host"]),
            [
                str(env.native_python(cfg["host"])),
                "-B",
                str(HERE / "school.py"),
                "--worker",
                *sys.argv[1:],
            ],
        )
    cfg = env.config(args.config)
    import time

    import assets
    from a_pilot.common import savej

    with tempfile.TemporaryDirectory() as tmp:
        proof = doctor(cfg, Path(tmp), ["D", "E"])
        s = cfg["storage"]

        def guard():
            inspect(s, expected_id=proof["storage"]["mount_id"])

        for row in SMOKE:
            asset = assets.acquire(
                cfg["host"]["native"], s["usdz"], row, not args.check, guard
            )
            print(
                "SMOKE", row["revision"], asset["origin"], asset["sha256"], flush=True
            )
            assets.timing(Path(asset["path"]), row)
        path = s["archive"] / "preflight"
        path.mkdir(exist_ok=True)
        out = path / f"{time.time_ns()}.json"
        savej(out, proof)
        print("Verified", proof["bridge"], out, flush=True)
    if args.smoke:
        smoke_groups(args.config)


if __name__ == "__main__":
    main()
