"""List experiments or run one independent protocol script."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "experiments.csv").open(encoding="utf-8") as f:
        entries = list(csv.DictReader(f))
    # Pass experiment-specific help to the selected script.
    parser = argparse.ArgumentParser(description=__doc__, add_help=not (
        len(sys.argv) > 1 and sys.argv[1] in {r["id"] for r in entries}))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("experiment", nargs="?", choices=[r["id"] for r in entries])
    args, rest = parser.parse_known_args()
    if args.list or not args.experiment:
        for row in entries:
            print("{id:16} {metric:16} {methods} methods  {entry}".format(**row))
        return
    entry = next(row["entry"] for row in entries if row["id"] == args.experiment)
    sys.exit(subprocess.call([sys.executable, str(ROOT / entry), *rest]))


if __name__ == "__main__":
    main()
