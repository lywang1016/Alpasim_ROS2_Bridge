"""All attempts, including exits with no valid choice or complete official score."""

from step_C.online_c02.datasets import stream
from step_C.online_c02.local import G, O, P, load, read, require, rows, sha, write
from step_C.online_c02.validate import lines

from .assemble import array_hash
from .batch import LABELS
from .telemetry import samples


def run():
    results = []
    clocks = rows(O / "clocks.csv")
    for label in LABELS:
        jobs = sorted((P / "runs" / label).glob("run-*"))
        for attempt, job in enumerate(jobs, 1):
            clk = read(job / "request.json")
            scope = read(job / "live/start.json")["scope"]
            ident = scope["session"]
            seed = clk["seed"]
            q = lines(job / "live/choices.jsonl")
            first = clk["clock"]["first"]
            driver = stream(job, "model")
            sent = [r for r in lines(job / "live/sent.jsonl") if r["t0_us"] >= first]
            done = [r for r in lines(job / "live/done.jsonl") if r["t0_us"] >= first]
            require(
                len(sent) == len(done) == sum(r["sent"] is not None for r in q),
                "attempt coverage",
            )
            cfg = read(job / "setup/verified.json")
            sample = load(job / "trace" / f"sdk_{first}.npz")
            complete = (job / "finished.json").is_file()
            recovered = (job / "recovery.json").exists()
            log = (
                job / ("compose_resume.log" if recovered else "launch.log")
            ).read_text()
            sampler = samples(job)
            error = G / "technical" / job.name
            require(complete != (error / "failure.json").exists(), "unreviewed attempt")
            require(
                cfg["extension"] == read(G / "container.json")["bundle"], "attempt code"
            )
            data = dict(
                label=label,
                attempt=attempt,
                job=job,
                session=ident,
                run=label.split("-")[1],
                seed=seed,
                first_seed=driver[first]["seed"],
                first_us=first,
                first_xyz_sha=array_hash(sample["xyz"]),
                first_rot_sha=array_hash(sample["rot"]),
                first_cpu_rng=array_hash(sample["cpu_rng"]),
                first_cuda_rng=array_hash(sample["cuda_rng"]),
                **stream(job, "inputs")[first]["hashes"],
                planned_nodes=clk["clock"]["nodes"],
                planned_intervals=clk["clock"]["intervals"],
                observations=len(lines(job / "live/observations.jsonl")),
                driver_calls=len(driver),
                decisions=len(q),
                sent=len(sent),
                returned=len(done),
                last_observed_us=lines(job / "live/observations.jsonl")[-1]["t_us"],
                last_sent_us=sent[-1]["t0_us"],
                solver_failures=sum(x["n_fail"] for x in done),
                issued=sum(z["sent"] is not None and z["sent"] != z["edge"] for z in q),
                peak_gpu_MiB=sampler[:, 0].max(),
                gpu_samples=len(sampler),
                host_recovery=recovered,
                telemetry_http_400=log.count(
                    "Telemetry plot generation failed: HTTP Error 400"
                ),
                native_failures=log.count("Rollout FAILED:"),
                native_completed=log.count("Session COMPLETED:"),
                status="verified" if complete else "technical_exit",
                counted=int(complete and label.startswith("B-")),
            )
            if complete:
                gate = read(P / "reviews" / label / "gate.json")
                require(
                    gate["session"] == ident
                    and gate["status"] == "PASS"
                    and ident in {x["session"] for x in clocks},
                    "gate session",
                )
                data.update(
                    sha256=gate["seal"], wall_s=read(job / "finished.json")["wall_s"]
                )
            else:
                proof = read(error / "failure.json")
                require(
                    ident == proof["session"] and proof["published"] == len(sent),
                    "technical",
                )
                for rel, value in read(error / "files.json").items():
                    require(sha(job / rel) == value, "unsealed failure")
                data.update(
                    sha256=sha(error / "files.json"),
                    stop_step=proof["step"],
                    stop_us=proof["t0_us"],
                    mask_code="rm=6",
                    unknown_road=proof["unknown_road"],
                    unknown_obstacle=proof["unknown_obstacle"],
                )
            results.append(data)
    write(O / "attempts.csv", results)
    print(
        "attempts",
        len(results),
        "primary",
        sum(z["counted"] for z in results),
        "technical",
        sum(z["status"] == "technical_exit" for z in results),
    )


if __name__ == "__main__":
    run()
