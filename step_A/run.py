#!/usr/bin/env python3
"""A baseline. No command starts a rollout without --execute."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from a_pilot.common import readj, require, savej
import experiment as exp
import environment as env
import serial
from tools.check_storage import inspect


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in {
        "selftest": "Offline pin and inventory checks",
        "bootstrap": "Explicit setup of pinned components",
        "doctor": "Audit the machine, read only by default",
        "plan": "Preview phases, optionally freeze a new manifest",
        "asset": "Verify one cached asset, optionally acquire it",
        "configure": "Build and check one local scene config using Wizard NONE",
        "smoke": "One explicit development sample",
        "run": "Start one new frozen phase",
        "resume": "Recover one phase, skip verified results",
        "report": "Read back formal records and compute coverage",
        "evaluate": "Re-evaluate one original into a separate directory",
        "pair": "Compare independent sessions, RNG, ordered candidates and controls",
    }.items():
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        if name not in ("selftest", "plan"):
            cmd.add_argument("--config", type=Path, required=name != "smoke")
        if name == "bootstrap":
            for op in ("clone", "lfs", "env", "model", "pull-renderer"):
                cmd.add_argument("--" + op, action="store_true")
            cmd.add_argument("--load-images", type=Path)
            cmd.add_argument("--sha256")
        if name == "doctor":
            cmd.add_argument(
                "--probe", action="store_true", help="Write temporary test objects on persistent volume"
            )
            cmd.add_argument(
                "--container-test",
                action="store_true",
                help="Probe GPU in both images and execute BF16 arithmetic",
            )
        if name == "plan":
            cmd.add_argument("--through", choices=exp.PHASES, default="P1")
            cmd.add_argument("--freeze", type=Path)
        if name in ("asset", "configure", "smoke"):
            cmd.add_argument("--scene", required=True)
        if name in ("run", "resume", "report"):
            cmd.add_argument("--phase", choices=exp.PHASES, required=True)
            cmd.add_argument("--plan", type=Path, required=True)
        if name in ("run", "resume", "smoke"):
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
            mode.add_argument("--execute", action="store_true", help="Authorize native closed loop")
        if name in ("run", "resume", "smoke", "asset"):
            cmd.add_argument(
                "--fetch", action="store_true", help="Permit pinned metadata and missing asset download"
            )
        if name in ("plan", "run", "resume"):
            cmd.add_argument(
                "--ack-reuse",
                action="store_true",
                help="Approve same-record overlap after protocol review",
            )
        if name == "evaluate":
            cmd.add_argument("--job", type=Path, required=True)
            cmd.add_argument(
                "--source-plan", type=Path, help="Original plan folder for legacy offline input only"
            )
        if name in ("report", "evaluate", "pair", "configure"):
            cmd.add_argument("--out", type=Path, required=True)
        if name == "pair":
            cmd.add_argument("--left", type=Path, required=True)
            cmd.add_argument("--right", type=Path, required=True)
            cmd.add_argument("--strict", action="store_true")
    return p


def native_env(data):
    host = data["host"]
    if Path(sys.prefix) != host["native"] / ".venv":
        python = env.native_python(host)
        os.execve(
            python,
            [str(python), "-B", str(exp.ROOT / "run.py"), *sys.argv[1:]],
            env.child_env(host["hf_home"]),
        )
    env.dependencies(host["native"])


def summary(result, verbose=False):
    if not verbose:
        result = {k: v for k, v in result.items() if k not in ("pending_keys", "records")}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def compare(a):
    from batch_results import Completed, repeat

    def load(job, rep):
        alias = readj(job / "setup/verified.json")["alias"]
        timing = (
            readj(job / "plan" / (alias + "-timing.json"))
            if (job / "plan").is_dir()
            else dict(expected=readj(job / "setup/verified.json")["expected"])
        )
        return Completed(job, job, timing, rep, "pair")

    result = repeat(load(a.left, 1), load(a.right, 2))
    result["strict_pass"] = (
        all(
            result[k]
            for k in (
                "same_pinned_configuration",
                "different_projects",
                "different_asl_sessions",
                "fresh_model_loads",
                "session_seed_matches",
                "first_input_equal",
                "first_ordered_k_equal",
            )
        )
        and all(result["first_rng_equal"].values())
        and all(d["equal"] for d in result["comparisons"].values())
    )
    savej(a.out, result)
    summary(result)
    require(not a.strict or result["strict_pass"], "Strict pairing failed. See comparison output")


def main():
    a = parser().parse_args()
    command = a.command
    if command in ("plan", "selftest"):
        through = "P6" if command == "selftest" else a.through
        plan = exp.plan(through)
        if command == "plan" and a.freeze:
            require(through == "P1" or a.ack_reuse, "Review overlap before freezing later phases")
            savej(a.freeze, plan)
            exp.frozen(a.freeze, through)
        phases = {
            p: exp.describe([t for t in plan["tasks"] if t["phase"] == p])
            for p in exp.PHASES[: exp.PHASES.index(through) + 1]
        }
        summary(
            dict(
                protocol=plan["protocol"],
                sha256=plan["sha256"],
                phases=phases,
                cumulative=exp.describe(plan["tasks"]),
                intersection=173,
            )
        )
        return
    if command == "smoke":
        task = exp.smoke(a.scene)
        if not a.execute:
            info = exp.preview(task)
            if a.config:
                data = env.config(a.config)
                storage = data["storage"]
                inspect(storage, read_only=True)
                accepted, issues = serial.scan(storage["archive"], [task])
                info.update(verified=bool(accepted), issues=issues)
            summary(info)
            return
    require(a.config, "Supply --config for actual execution")
    data = env.config(a.config)
    h, storage = data["host"], data["storage"]
    if command == "bootstrap":
        env.bootstrap(a, data)
        return
    if command == "doctor":
        env.doctor(data, a.probe, a.container_test)
        return
    if command in ("run", "resume", "report"):
        frozen = exp.frozen(a.plan, a.phase)
        tasks = frozen["tasks"]
        if command == "report" or not a.execute:
            mount = inspect(storage, read_only=True)
            status = serial.progress(storage["archive"], tasks, a.phase)
            inspect(storage, expected_id=mount["mount_id"], read_only=True)
            status["phase"] = exp.describe([t for t in tasks if t["phase"] == a.phase])
            status["plan_sha256"] = frozen["sha256"]
            if command == "report":
                require(
                    not any(
                        a.out.resolve().is_relative_to(storage["archive"] / k)
                        for k in ("formal", "smoke")
                    ),
                    "Cannot write into attempts",
                )
                savej(a.out, status)
            summary(status)
            return
        require(a.phase == "P1" or a.ack_reuse, "Later phases require review and --ack-reuse")
    native_env(data)
    if command in ("evaluate", "pair", "configure", "asset"):
        mount = inspect(storage)
        guard = lambda: inspect(storage, expected_id=mount["mount_id"])
        if command != "asset":
            require(not os.path.lexists(a.out), "Choose a new output path")
            require(a.out.resolve().is_relative_to(storage["archive"]), "Output must be inside archive")
            require(
                a.out.resolve().relative_to(storage["archive"]).parts[0] not in ("smoke", "formal"),
                "Keep independent outputs outside accepted attempts",
            )
        if command == "evaluate":
            from evaluate import evaluate

            env.check_native(h["native"], exp.LOCK)
            exp.inventory()
            output = evaluate(
                a.job.resolve(),
                a.out.resolve(),
                h["native"],
                storage["usdz"],
                a.source_plan or a.job / "plan",
            )
            summary(output)
        elif command == "pair":
            compare(a)
        else:
            from assets import acquire

            pai, edge, dev = exp.inventory()
            row = (pai | edge | dev)[a.scene]
            asset = acquire(h["native"], storage["usdz"], row, command == "asset" and a.fetch, guard)
            if command == "configure":
                from native_run import prepare

                env.check_native(h["native"], exp.LOCK)
                task = exp.make_task(row, "preview", 1, exp.fingerprint())
                a.out.mkdir()
                settings = prepare(h["native"], h["hf_home"], a.out.resolve(), task, asset, h["gpu"])
                subprocess.run(
                    [
                        "docker",
                        "compose",
                        "-p",
                        settings["project"],
                        "-f",
                        a.out / "setup/compose-a.yaml",
                        "config",
                        "-q",
                    ],
                    check=True,
                )
                summary(settings)
            else:
                summary(asset)
        guard()
        return
    require(command in ("run", "resume", "smoke") and a.execute, "Execution requires --execute")
    health = env.doctor(data, probe=True, container=True)
    if command == "smoke":
        serial.dispatch(data, health, command, [task], "smoke", exp.pin(task), a.fetch)
    else:
        serial.dispatch(data, health, command, tasks, a.phase, frozen["sha256"], a.fetch)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, ImportError) as exc:
        sys.exit(f"BLOCK {exc}")
