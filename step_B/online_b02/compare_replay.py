"""Compare deterministic replay products, with the two different run roots explicit."""

import argparse
import csv
import hashlib
from pathlib import Path


def entries(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(batch, original, scratch, report):
    source = batch / "reviews"
    replay = scratch / "replay/reviews"
    files = sorted(source.glob("*/*.csv"))
    if len(files) != 6 * 8 or len(list(replay.glob("*/*.csv"))) != len(files):
        raise ValueError("incomplete session reviews")
    pairs = [
        (str(p.relative_to(batch)), p, replay / p.relative_to(source)) for p in files
    ]
    combined = scratch / "out"
    wanted = {p.name for p in original.glob("*.csv")} - {
        "changed_files.csv",
        "local_files.csv",
        "inputs.csv",
    }
    if {p.name for p in combined.glob("*.csv")} != wanted:
        raise ValueError("incomplete aggregate tables")
    pairs.extend((name, original / name, combined / name) for name in sorted(wanted))
    pairs.extend(
        (f"figures/{p.name}", p, combined / "figures" / p.name)
        for p in sorted((original / "figures").glob("*.png"))
    )
    pairs.append(("RESULTS.md", original / "RESULTS.md", combined / "RESULTS.md"))
    with report.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "original_sha256", "replay_sha256", "comparison"])
        for name, a, b in pairs:
            digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)]
            check = "identical"
            if name == "attempts.csv":
                # The offline replay links its runs directory to the same sealed jobs.
                left, right = entries(a), entries(b)
                for row in left + right:
                    row["job"] = Path(row["job"]).resolve(strict=True)
                if left != right:
                    raise ValueError(name)
                check = "equal after resolving job symlinks"
            elif digests[0] != digests[1]:
                raise ValueError(name)
            writer.writerow([name, *digests, check])
    print(
        len(files),
        "session CSVs,",
        len(wanted),
        "aggregate CSVs, figures and RESULTS agree",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    compare(args.batch, args.original, args.scratch, args.report)
