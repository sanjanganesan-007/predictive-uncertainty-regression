"""Reproduce every table and figure:  python run_all.py   (~10 min on 2 CPU cores)"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for cmd in (["run_synthetic.py", "--seeds", "5"], ["run_real.py", "--splits", "5"],
            ["run_failure_case.py", "--R", "20"]):
    print(">>", *cmd, flush=True)
    subprocess.run([sys.executable, *cmd], check=True, cwd=ROOT)
