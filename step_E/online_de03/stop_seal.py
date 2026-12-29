"""Hash a stopped attempt outside the immutable run directory."""

import sys
from pathlib import Path
from step_C.online_c02.local import P, sha, save, require


def freeze(job, folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "stop_seal.json"
    require(
        not target.exists() and not (job / "finished.json").exists(), "closed stop only"
    )
    hashes = {
        str(f.relative_to(job)): sha(f)
        for f in sorted(job.rglob("*"))
        if f.is_file() and not f.is_symlink() and ".usdz" not in f.name
    }
    save(target, hashes)
    print(job, len(hashes), sha(target))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(path.parts) == 1:
        (file,) = (P / "runs" / path).glob("run-*/live/fault_*.npz")
        path = file.parents[1]
    freeze(path, P / "reviews" / path.parent.name / path.name)
