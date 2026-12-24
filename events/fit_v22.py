"""Fit independent V22 ensembles from authorized event caches."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

GROUPS = ((42, 43, 44), (1044, 1045, 1046), (2046, 2047, 2048))
HERE = Path(__file__).resolve().parent


def train(root):
    root.mkdir(parents=True, exist_ok=False)
    (root / "groups.json").write_text(json.dumps(GROUPS))
    stages = [
        ("c2_joint_data", "projections", {}),
        ("c2_moments", "moment_models", {"base": "projections"}),
        ("c2_profile", "profile_models", {"base": "moment_models"}),
        ("c2_consensus", "consensus_models", {"base": "moment_models", "models": "profile_models"}),
        ("c2_events", "event_models", {"base": "moment_models", "models": "profile_models",
                                        "consensus": "consensus_models"}),
    ]
    for script, dest, refs in stages:
        args = [sys.executable, "-B", "-u", str(HERE / (script + ".py")), "fit",
                "--runs", str(root / dest), "--scores", str(root / "joint"),
                "--seeds", *(str(s) for seeds in GROUPS for s in seeds)]
        for key, name in refs.items():
            args.extend(["--" + key, str(root / name)])
        print("stage", script, flush=True)
        subprocess.run(args, check=True)
    subprocess.run([sys.executable, "-B", "-u", str(HERE / "score_v22.py"), str(root)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root.resolve())
