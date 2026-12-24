"""Run on an actual JamShield checkout. No mocks or training-result substitutions."""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        def invoke(action, failure=None):
            cmd = [sys.executable, "-B", str(root/"audit.py"), action, "B2",
                   "--out", tmp, "--raw", str(args.raw), "--device", args.device, "--smoke"]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(action, "exit", result.returncode, flush=True)
            if (not failure and result.returncode) or (failure and (
                    not result.returncode or failure not in result.stdout)):
                raise RuntimeError(result.stdout)
        invoke("prepare")
        invoke("train")
        invoke("evaluate")
        invoke("create-manifest")
        invoke("verify")
        base = out/"smoke"/"B2"
        with (base/"folds.csv").open(newline="") as f:
            folds = list(csv.DictReader(f))
        if len(folds) != 9 or (out/"fresh").exists():
            raise AssertionError("Expected three seeds and three smoke folds only")
        seal = base/"artifact_manifest.sha256"
        original = seal.read_bytes()
        seal.write_bytes(b"tampered\n"+original)
        invoke("verify", "Manifest mismatch")
        invoke("create-manifest", "Manifest mismatch")
        if seal.read_bytes() != b"tampered\n"+original:
            raise AssertionError("Overwrote existing seal")
        seal.write_bytes(original)
        target = base/"42"/"constant"/"predictions.npz"
        with target.open("ab") as f:
            f.write(b"tampered")
        invoke("verify", "Manifest mismatch")
        print("PASS: real manifest, fixed small sample, integrity and negative tests")


if __name__ == "__main__":
    main()
