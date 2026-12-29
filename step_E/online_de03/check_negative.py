"""Try to invalidate real post-run records in memory, with no writes to experiment files."""

from pathlib import Path
import sys


def prove(folder):
    sys.path.insert(0, str(folder))
    import verify

    pilot = verify.read(folder / "tables/pilot.csv")
    groups = {
        r["label"]: r["status"] for r in verify.read(folder / "tables/sessions.csv")
    }
    for label, status in groups.items():
        seq = [v for v in pilot if v["group"] + "-" + v["run"] == label]
        if status == "PASS":
            verify.check(seq, label)
            continue
        verify.confirm(label, seq)
        for step, name, value in [
            (-1, "issued", "1"),
            (-1, "out_hash", "0" * 64),
            (-1, "terminal", "1"),
            (-1, "p_ok", "1"),
            (-1, "n_mpc", "65"),
            (0, "input_end_us", seq[1]["input_end_us"]),
            (1, "t0_us", seq[0]["t0_us"]),
            (2, "st_calls", "0"),
            (3, "branch", "invalid"),
            (5, "out_F", "0"),
            (6, "max_pos_m", "0.001"),
            (7, "p_hash", "e" * 64),
        ]:
            variant = seq.copy()
            variant[step] = dict(seq[step], **{name: value})
            try:
                verify.confirm(label, variant)
            except (AssertionError, ValueError) as exc:
                print("rejected", label, step, name, str(exc).splitlines()[0])
            else:
                raise AssertionError((label, step, name, "incorrectly accepted"))
    print("PASS", len(groups), "session tables")


if __name__ == "__main__":
    prove(Path(sys.argv[1]).resolve(strict=True))
