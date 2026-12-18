"""Reproduce data preparation, main models, sensitivity checks, figures, and data checks.

Usage:
  python run_all.py          # Steps 01-05 (~30s)
  python run_all.py --full   # Include step 06 resampling checks (~20 min)
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "scripts")

STEPS = [
    "01_prepare_data.py",
    "02_main_analysis.py",
    "03_sensitivity.py",
    "04_make_figures.py",
    "05_data_checks.py",
]


def run_step(name):
    print(f"\n--- Running {name} ---", flush=True)
    proc = subprocess.run([sys.executable, "-u", os.path.join(SCRIPTS, name)], cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Also run 06_resampling_checks.py")
    args = ap.parse_args()
    for s in STEPS:
        run_step(s)
    if args.full:
        run_step("06_resampling_checks.py")


if __name__ == "__main__":
    main()
