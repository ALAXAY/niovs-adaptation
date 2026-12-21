"""Reproducibility check of the NIOVS archive."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(folder, script, *flags):
    print(folder, script, *flags, flush=True)
    subprocess.run([sys.executable, "-B", script, *flags], cwd=ROOT / folder, check=True)

def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--full", action="store_true")
    opt = arg.parse_args()
    lines = (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("SHA-256 mismatch: " + name)
    print("SHA-256 OK", len(lines), flush=True)
    run("algorithm", "test_algorithm.py")
    run("algorithm", "reproduce.py", "--all")
    if opt.full:
        run("experiments/Fesenko_NIOVS_Supplement", "verify.py", "--full")
        run("experiments/NIOVS_Exp10", "verify.py")
        run("experiments/NIOVS_Exp11", "verify.py")
    print("PASS", flush=True)

if __name__ == "__main__":
    main()

