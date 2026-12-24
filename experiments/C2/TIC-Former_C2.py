"""tic-former C2"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from report import report


def replay(root, key, seed, fold):
    from archived import ensemble, direct
    if key == "ensemble":
        return ensemble(root, fold)
    return direct(root, key, seed, fold)


if __name__ == "__main__":
    print("tic-former C2")
    report(__file__, replay)
