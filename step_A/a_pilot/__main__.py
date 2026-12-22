"""Historical regression only. Use step_A/run.py for the serial runner."""
import argparse
import json
from pathlib import Path

from .regression import e4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check-e4"])
    parser.add_argument("--out", required=True, type=Path)
    checks = e4(parser.parse_args().out)
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
