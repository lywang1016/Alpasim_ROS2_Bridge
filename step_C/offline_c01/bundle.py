"""Build a return tree after a second clean run. No raw logs or maps are copied."""

import json, sys, shutil, platform, zipfile, subprocess, importlib.metadata, collections
from common import *
from guard import verify_lock

G = Path(os.environ["G"])
T = Path(os.environ["T"])
Z = Path(os.environ["Z"])
KIT = Path(os.environ["KIT"])
N = Path(os.environ["N"])
R = Path(os.environ["R"])


def command(*args):
    return subprocess.check_output(args, text=True)


def status(path, *scope):
    return command(
        "git",
        "--no-optional-locks",
        "-c",
        "lfs.storage=" + str(T / "lfs"),
        "-C",
        path,
        "status",
        "--porcelain",
        "--",
        *scope,
    )


def nbytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def timing(p):
    lines = read(p).splitlines()

    def val(k):
        return next(q for q in lines if k in q).rsplit(": ", 1)[-1]

    elapsed = sum(float(v) * 60**i for i, v in enumerate(val("Elapsed (wall").split(":")[::-1]))
    check(val("Exit status") == "0", str(p))
    return dict(
        stage=p.stem,
        wall_s=elapsed,
        peak_RSS_KiB=int(val("Maximum resident")),
        cpu_user_s=val("User time"),
        cpu_system_s=val("System time"),
    )


def resources(meta, result, other):
    stages = [
        "prepilot",
        "pilot",
        "rest",
        "dyn",
        "run",
        "rehydrate",
        "vector",
        "scalar",
        "cross",
        "tables",
        "unit",
        "plots",
        "post",
    ]
    primary = [timing(G / "pre.time")] + [timing(T / (k + ".time")) for k in stages]
    again = [timing(other / "workspace/gate/pre.time")] + [
        timing(other / "workspace/work" / (k + ".time")) for k in stages + ["review"]
    ]
    metrics = [dict(scope="first_process", **p) for p in primary] + [
        dict(scope="clean_repeat_process", **p) for p in again
    ]
    for run, m in meta.items():
        for name in ["read_asl_state_s", "asset_preprocess_s", "load_sdk_s", "prepare_s"]:
            metrics.append(dict(scope=run, stage=name, wall_s=m[name]))
    dt = list(rows(OUT / "timings.csv"))
    for title, valid in [("full", 1), ("tail", 0), ("all", None)]:
        for name in dt[0]:
            if not name.endswith("_ms"):
                continue
            arr = [
                float(z[name])
                for z in dt
                if (valid is None or int(z["available"]) == valid) and z[name] != "NA"
            ]
            if arr:
                metrics.append(
                    dict(
                        scope=title,
                        stage=name,
                        n=len(arr),
                        p50_ms=np.median(arr),
                        p95_ms=np.percentile(arr, 95),
                    )
                )
    other_cost = {
        "cache": nbytes(CACHE),
        "measured_output": nbytes(OUT),
        "measured_figures": nbytes(G / "figures"),
        "raw_logical_excl_links": sum(
            a["bytes"] for a in get(BATCH / "raw_manifest.json").values() if "link" not in a
        ),
        "first_cache_allocated": int(command("du", "-s", "-B1", CACHE).split()[0]),
        "first_output_allocated": int(command("du", "-s", "-B1", OUT).split()[0]),
    }
    metrics.extend(dict(scope="disk", stage=k, bytes=v) for k, v in other_cost.items())
    write(result / "resources.csv", metrics)
    return dict(
        wall_timed_stages_s=sum(z["wall_s"] for z in primary),
        peak_single_stage_KiB=max(z["peak_RSS_KiB"] for z in primary),
        disk=other_cost,
    )


def replication(other):
    for p in [G, other / "workspace/gate"]:
        check(read(p / "pre.ok") == read(p / "post.ok") == "PASS", "raw sha256")
        check(sha(p / "raw.before") == sha(p / "raw.after") == sha(G / "raw.before"), "raw tree")
    tested = {}
    second = other / "result"
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        name = p.relative_to(OUT).as_posix()
        q = second / name
        if name == "timings.csv":
            continue
        if name == "states_routes.csv":
            left, right = [list(rows(z)) for z in [p, q]]
            for row in left + right:
                del row["route_ms"]
            check(left == right, name)
            tested[name] = "all except route_ms"
        elif name.endswith(".gz"):

            def content_digest(x):
                with gzip.open(x, "rb") as h:
                    h0 = hashlib.sha256()
                    for block in iter(lambda: h.read(1024**2), b""):
                        h0.update(block)
                    return h0.hexdigest()

            check(content_digest(p) == content_digest(q), name)
            tested[name] = "uncompressed SHA-256 " + content_digest(p)
        else:
            check(sha(p) == sha(q), name)
            tested[name] = "identical bytes"
    for p in (G / "figures").glob("*"):
        check(sha(p) == sha(other / "workspace/gate/figures" / p.name), p.name)
        tested["figures/" + p.name] = "identical bytes"
    return tested


def evidence(dest, other):
    seal = verify_lock()
    tests = dest / "tests"
    copies = {
        f"Trajectory_Score_v1/{s}.py": f"Trajectory_Score_v1/{s}.py"
        for s in ["scoring", "progress_score", "dynamics"]
    }
    copies.update(
        {"span.cpp": "reference/BEV01/reproduce/span.cpp", "helpers/replay.py": "helpers/replay.py"}
    )
    for f, source in copies.items():
        check(sha(ROOT / f) == sha(HAND / source), f)
    for name in ["decisions.csv", "candidates.csv"]:
        check(sha(OUT / "replay" / name) == sha(CACHE / "supplied_replay" / name), "adapter")
    for name in ["baseline.json", "reference.csv", "opportunities_19.csv"]:
        check(sha(G / "from_bev" / name) == sha(HAND / "audit_only" / name), "historical")
    for src, target, n in [
        (G / "test_score.log", "test_score.log", 46),
        (G / "test_replay.log", "test_replay.log", 3),
        (T / "unit.log", "test_c01.log", 10),
    ]:
        check("Ran " + str(n) + " tests" in read(src) and read(src).endswith("OK"), src.name)
        shutil.copyfile(src, tests / target)
    with zipfile.ZipFile(Z) as f:
        historical = json.loads(f.read("checks.json"))["integrity"]["binding_source"]
        check(
            hashlib.sha256(f.read("REPORT.md")).hexdigest() == sha(HAND / "reference/BEV01/REPORT.md"),
            "archived report",
        )
    source = get(T / "after.json")
    for k in set(source) - {"repos"}:
        check(source[k] == historical[k], k)
    a = status(R, "step_A")
    check(
        hashlib.sha256(a.encode()).hexdigest() == historical["repos"]["bridge"]["status_digest"],
        "existing edits",
    )
    for k in ["working_step_A", "native"]:
        check(source["repos"][k] == historical["repos"][k], k)
    meta = {r: get(CACHE / (r + "_meta.json")) for r in RUNS}
    recovered = {r: get(CACHE / "audit" / (r + ".json")) for r in RUNS}
    for run, m in meta.items():
        for k, u in [("asset_sha", "sha_asset"), ("asl", "asl"), ("wizard", "wizard"), ("n", "n")]:
            check(m[k] == recovered[run][u], k)
        files = (BATCH / m["attempt"] / "trace").glob("sdk_*.npz")
        check(
            {p.stem[4:]: sha(p) for p in files}
            == {z["t0_us"]: z["sdk_sha"] for z in rows(CACHE / (run + "_clock.csv"))},
            "sdk clock hashes",
        )
    ds = resources(meta, dest, other)
    refsha = get(G / "from_bev/baseline.json")["source_sha256"]
    check(refsha == sha(Z), "BEV archive")
    integrity = dict(
        binding=source,
        step_A_prior=a.splitlines(),
        unrelated_status=status(R, ".", ":(exclude)step_A", ":(exclude)step_C").splitlines(),
        native_status=status(N).splitlines(),
        pre_post_tree_sha256=sha(G / "raw.before"),
        pre_post_raw_check="PASS",
        previous_bridge=historical["repos"]["bridge"],
    )
    versions = {
        p: importlib.metadata.version(p)
        for p in [
            "numpy",
            "scipy",
            "shapely",
            "polars",
            "matplotlib",
            "pillow",
            "protobuf",
            "grpcio",
            "omegaconf",
            "pandas",
        ]
    }
    host = dict(
        cpu=next(
            z.split(":")[-1].strip()
            for z in read("/proc/cpuinfo").splitlines()
            if z.startswith("model name")
        ),
        logical=os.cpu_count(),
        affinity=len(os.sched_getaffinity(0)),
        memory=read("/proc/meminfo").splitlines()[0],
        platform=platform.platform(),
        python=sys.version,
        python_binary=os.environ["PY"],
        compiler=command("g++", "--version").splitlines()[0],
        versions=versions,
        threads={
            k: os.environ[k]
            for k in [
                "CUDA_VISIBLE_DEVICES",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "POLARS_MAX_THREADS",
            ]
        },
        workers=1,
    )
    provenance = dict(
        batch=BATCH.name,
        experiment="C01 fixed candidates / S v1",
        paths={k: os.environ[k] for k in ["P", "W", "N", "R", "L", "K", "KIT", "U", "Z"]},
        fingerprints={
            str(f): sha(f)
            for f in [
                KIT,
                HAND / "SHA256SUMS",
                HAND / "TASK_C01.md",
                HAND / "Trajectory_Score_v1/a01r_index.csv",
                HAND / "Trajectory_Score_v1/a01r_hashes.json",
                HAND / "audit_only/reference.csv",
                BATCH / "A01R_Candidate_Audit_Return.zip",
                Z,
            ]
        },
        integrity=integrity,
        machine=host,
        metadata=meta,
        independent_sessions=recovered,
        vendored={k: dict(source=v, sha256=sha(ROOT / k)) for k, v in copies.items()},
        seal=seal,
        config=dict(
            roi=[-80, -80, 240, 80],
            nx=1280,
            ny=640,
            spacing_m=0.25,
            margin_m=0.5,
            weights=[6, 7, 4],
            combined=True,
            road="road_edge_proxy",
            axis="t0 rig +X forward +Y left",
            clock_us=100000,
            horizon=64,
            seed=20261226,
        ),
    )
    put(dest / "provenance.json", provenance)
    rep = replication(other)
    put(tests / "repeat.json", rep)
    for src, title in [
        (G / "pilot.json", "pilot.json"),
        (T / "separate.log", "supplied_replay.json"),
        (G / "from_bev/baseline.json", "baseline.json"),
        (T / "vector.log", "vector.log"),
        (T / "scalar.log", "scalar.log"),
        (T / "tables.log", "tables.log"),
        (CACHE / "dyn_proxy/summary.json", "dynamic_proxy.json"),
        (HAND / "Trajectory_Score_v1/a01r_index.csv", "a01r_index.csv"),
        (CACHE / "dyn_proxy/dynamics.csv", "dynamic_proxy.csv"),
    ]:
        shutil.copyfile(src, tests / title)
    pilot = get(G / "pilot.json")["decisions"]
    full = {tuple(row[k] for k in KEY): row for row in rows(OUT / "replay/decisions.csv")}
    for z in pilot:
        m = full[tuple(str(z[k]) for k in KEY)]
        check(
            m["winner"] == ("" if z["winner"] is None else str(z["winner"]))
            and m["scored"] == str(z["scored"]),
            "pilot",
        )
    for name in ["contact_context.csv", "case_review.csv"]:
        shutil.copyfile(other / "result" / name, dest / name)
    layer = load(CACHE / "layers.npz")
    direct = collections.Counter(z["kind"] for z in rows(tests / "direct.csv"))
    checks = dict(
        raw_integrity="PASS",
        raw_sha_runs=4,
        working_A_vs_BEV01="byte identities and git status identical",
        tests_passed={"v1": 46, "adapter": 3, "local": 10},
        initial_cases=pilot,
        locked=seal,
        external_replay_byte_match=True,
        baseline_rebuilt=True,
        vector_mismatches=sum(z["differences"] != "-" for z in rows(OUT / "vector_check.csv")),
        score=get(CACHE / "scores_check.json"),
        crosscheck=get(CACHE / "crosscheck.json"),
        checks_by_kind=direct,
        repeat_comparisons=len(rep),
        resources=ds,
        cell_masks={k: dict(collections.Counter(map(str, layer[k].ravel()))) for k in ["om", "rm"]},
        exact_05={k: int((layer[k] == 0.5).sum()) for k in ["obs", "road"]},
        between_4_10=int(((layer["obs"] > 4) & (layer["obs"] < 10)).sum()),
        application=dict(
            alignment="PASS",
            geometric_reproduction="PASS",
            scoring="PASS",
            causal_offline_inputs="PASS",
            road="REVIEW",
            route="REVIEW",
            filter="PASS",
            controller_tracking="REVIEW",
            closed_loop="REVIEW",
        ),
    )
    put(dest / "checks.json", checks)
    print(ds, host["cpu"], "comparisons", len(rep))


def bundle(folder, other, report):
    shutil.copytree(OUT, folder)
    shutil.copytree(G / "figures", folder / "figures")
    code = folder / "code/step_C"
    local = code / ROOT.name
    for pattern in [
        "*.py",
        "helpers/replay.py",
        "Trajectory_Score_v1/*.py",
        "span.cpp",
        "run.sh",
        "README.md",
        "DEVELOPMENT_UPDATE.md",
        "REPRODUCE.md",
    ]:
        for p in ROOT.glob(pattern):
            target = local / p.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(p, target)
    shutil.copy2(ROOT.parent / "README.md", code / "README.md")
    for guide in ["DEVELOPMENT_UPDATE.md", "REPRODUCE.md"]:
        shutil.copyfile(ROOT / guide, folder / guide)
    shutil.copyfile(report, folder / "REPORT.md")
    evidence(folder, other)
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    (folder / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(folder)}\n" for p in paths))
    subprocess.run([sys.executable, "-B", local / "verify_return.py", folder], check=True)
    archive = folder.with_name("C01_A01R_Return.zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as f:
        for p in paths + [folder / "SHA256SUMS"]:
            f.write(p, p.relative_to(folder))
    with zipfile.ZipFile(archive) as f:
        check(f.testzip() is None, "archive CRC")
    print(archive, archive.stat().st_size, sha(archive))


if __name__ == "__main__":
    bundle(*[Path(a).resolve() for a in sys.argv[1:]])
