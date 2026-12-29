"""Verify local accelerator availability, native revision, images, SDK and cached model."""

import shutil
import subprocess

import environment as host

from .local import G, N, P, Path, a_job, os, read, require, save

if __name__ == "__main__":
    require(shutil.disk_usage(P.parent).free > 20 * 2**30, "disk budget")
    rev = subprocess.check_output(["git", "-C", N, "rev-parse", "HEAD"], text=True).strip()
    require(rev == read(a_job("S2") / "trace/evidence.json")["active_source"], "revision drift")
    record = dict(
        device=host.device("0"),
        images=host.images(),
        deps=host.dependencies(N),
        weights=host.weights(Path(os.environ["HF_HOME"])),
        space=shutil.disk_usage(P.parent).free,
    )
    save(G / "host.json", record)
    print(record["device"]["name"], record["weights"], record["space"])
