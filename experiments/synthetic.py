"""Generated data for exporter tests only. Never read a machine configuration or scene."""

from pathlib import Path
import tempfile
from check_package import check
from exporter import DICTIONARY, payload, write_zip
from release import plan, head, pin


def fixture(group="A"):
    rows = plan(group, "SYNTHETIC")
    scenes = []
    attempts = []
    columns = list(DICTIONARY)
    for i, row in enumerate(rows):
        name = "fake-" + str(i)
        uid = row["scene_id"]
        times = [100.0, 99.0 + i % 3, 101.0 + i % 7]
        t0 = 10000000
        end = t0 + 200000
        fault, off = i % 11 == 0, i % 7 == 0
        collision = fault or i % 13 == 0
        score = 0.0 if fault or off else (i % 10 + 1) / 10
        cells = dict.fromkeys(columns[columns.index("X") : columns.index("EY")], 1)
        del cells["DG"]
        for k in "DC DD DE DF".split():
            cells[k] = None
        cells.update(
            X=score,
            Y=int(fault),
            Z=int(off),
            AA=int(fault or off),
            AB=0,
            AK=0,
            AL=int(collision),
            AM=int(fault),
            AN=int(off),
            AO=int(fault or off),
            AP=int(collision or off),
            AR=int(fault or off),
            EA=2,
            EB=24,
            EC=0,
            FF=5.0 + i % 3,
            FG=15.0,
            FW=0,
            FX=0,
            FY=0,
            FZ=10.0,
        )
        steps = []
        for j, val in enumerate(times):
            t = t0 + j * 100000
            steps.append(
                dict(
                    terminal=j == 2,
                    t0_us=t,
                    driver_ms=val,
                    controller_ms=4 if j < 2 else None,
                    model_ms=5.0,
                    gpu_ms=3.0,
                    service_ms=12.0,
                    input_end_us=t + (6400000 if group in "CE" else 0),
                    frames=21,
                )
            )
        base = {k: row[k] for k in ("group", "scene_id", "uuid", "revision", "key")}
        base.update(attempt_id=name, seal_sha256=pin(name), allocated_bytes=4096)
        attempts.append(
            dict(
                **base,
                state="CAPTURED",
                reason=None,
                started=True,
                technical=False,
                failure_type="synthetic",
                start_ns=i * 10**10,
                end_ns=(i + 1) * 10**10,
                retry_of=None,
                adopted=True,
                log="SYNTHETIC/" + name,
                gpu_seconds=10.0,
                gpu_basis="fixture",
                cache_bytes=0,
            )
        )
        scenes.append(
            dict(
                **base,
                mode="SYNTHETIC",
                synthetic=True,
                valid=True,
                replicate=1,
                score_verified=True,
                access_verified=True,
                cost_verified=True,
                official_u=score,
                recomputed_u=score,
                collision=collision,
                fault=fault,
                offroad=off,
                early_end=False,
                driver_rpc_ms=times,
                steps=steps,
                asset_sha256=pin(uid),
                cells=cells,
                missing={},
                control=dict(delivered=2, held=0),
                render_us=t0 - 2200000,
                t0_us=t0,
                t_plan_us=end + 6300000,
                T_src_us=end + 6400000,
                t_star_us=end,
                score_end_us=end,
                actual_end_us=end,
                last_control_us=end - 100000,
            )
        )
    meta = dict(
        mode="SYNTHETIC",
        commit=head(),
        configuration="generated",
        software="generated",
        hardware={
            "name": "SYNTHETIC",
            "memory.total": "0",
            "parameters": {"unique_parameters": 100},
        },
    )
    return rows, scenes, attempts, meta, []


def generate(root):
    folder = root / "SYNTHETIC" / "A"
    folder.mkdir(parents=True)
    summary, files = payload(folder, *fixture())
    path = folder / "SYNTHETIC.zip"
    write_zip(path, files, lambda: None, lambda p: check(p, "SYNTHETIC"))
    return path


if __name__ == "__main__":
    print(generate(Path(tempfile.mkdtemp(prefix="ae01-generated-"))))
