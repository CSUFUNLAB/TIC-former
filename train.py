"""Run the complete TIC-Former workflow for one protocol."""
import argparse
from pathlib import Path

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=run.FOLDS)
    parser.add_argument("--raw", type=Path, help="Folder containing the original CSVs")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--smoke", action="store_true", help="One epoch on a small subset only")
    args = parser.parse_args()
    dataset = "round1" if args.protocol.startswith("C") else "jamshield"
    raw = args.raw or Path("data") / dataset
    target = args.out / ("smoke" if args.smoke else "fresh") / args.protocol
    if not raw.is_dir():
        parser.error(f"Missing {raw}. See DATA.md or use --raw PATH.")
    if target.exists():
        parser.error(f"{target} already exists. Choose another --out directory.")
    run.torch.set_num_threads(2)
    for action in ("prepare", "train", "evaluate", "verify"):
        print(f"[{args.protocol}] {action}", flush=True)
        run.experiment(argparse.Namespace(
            action=action, protocol=args.protocol, raw=raw, out=args.out,
            smoke=args.smoke and action != "prepare", device="cpu", workers=0,
        ))
    print("Smoke test only" if args.smoke else "Evaluation complete", target / "scores.csv")


if __name__ == "__main__":
    main()
