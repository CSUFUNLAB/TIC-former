"""TIC-Former | B2"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from report import run_public


def replay(root, key, seed, fold):
    from archived import public
    return public(root, "B2", key, seed, fold)


if __name__ == "__main__":
    run_public(__file__, replay)
