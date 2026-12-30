"""Run the CSTGF example or a set of experiments on the CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TASKS = {
    "example": "Fit two linear predictors and track a single smooth trajectory.",
    "synthetic": "Train and evaluate the predictors on the three controlled sets.",
    "clocks": "Replay the archived clocks and evaluate the forecasts.",
    "full": "Run the controlled, clock, transfer and GPS experiments.",
}


def run(script, *args):
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", str(ROOT / script), *args],
                   cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=TASKS, default="example")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Check the package files and exit.")
    group.add_argument("--list", action="store_true", help="List the available tasks.")
    args = parser.parse_args()
    if args.list:
        for name, summary in TASKS.items():
            print(f"{name:12}{summary}")
        return
    option = "--check" if args.check else "--" + args.task
    try:
        run("code/run_all.py", option)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None


if __name__ == "__main__":
    main()
