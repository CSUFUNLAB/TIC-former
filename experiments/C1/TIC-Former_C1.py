"""C1: common event features and validation-selected residual scales."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from report import report


def configure(parser):
    parser.add_argument("--direct", type=Path, nargs="?", const=Path("."),
                        help="Optional control without the event prior; accepts a checkpoint directory.")
    args = parser.parse_args()

    def replay(root, key, seed, fold):
        if args.direct is None:
            from neural import c1
            return c1(root, key, seed, True)
        from train import run
        path = root/"local_runs"/"tic_C1_direct_01" if args.direct==Path(".") else args.direct
        return run((root, path, key, int(seed), "verify"))

    if args.direct is None:
        return args, "shared.json", "", replay
    return args, "counts.json", "_direct", replay


if __name__ == "__main__":
    print("tic-former C1")
    report(__file__, None, configure)
