"""Run every step of the analysis in order, stopping at the first failure.

Usage:
    python run_all.py                           (everything: about 45 minutes on 12 cores)
    python run_all.py --skip-tuning             (about 2 minutes; see below)
    python run_all.py --data path/to/data.csv   (data.csv somewhere other than this folder)

--skip-tuning skips the four grid searches (train_ridge.py and train_lgbm.py, on both splits)
and evaluates with the settings saved in results/*_cv.csv, which are committed. The test
numbers and figures come out the same as in a full run.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def steps(data, skip_tuning):
    """(script, arguments, what it does, is it a tuning step) in run order."""
    plan = [
        ("explore_data.py", [str(data)], "read data.csv once, save the process variables", False),
        ("make_plots.py", [], "EDA figures", False),
        ("check_data.py", [], "data checks, titer decline vs substrate, Brown-Forsythe test", False),
        ("split_batches.py", [], "train/test splits and CV folds", False),
        ("train_ridge.py", [], "tune ridge (main split)", True),
        ("train_lgbm.py", [], "tune LightGBM (main split, ~16 min)", True),
        ("evaluate.py", [], "score the 18 test batches", False),
        ("plot_results.py", [], "result figures", False),
        ("train_ridge.py", ["--split", "secondary"], "tune ridge (secondary split)", True),
        ("train_lgbm.py", ["--split", "secondary"], "tune LightGBM (secondary split, ~25 min)", True),
        ("evaluate.py", ["--split", "secondary"], "score the 30 APC batches", False),
    ]
    return [(script, args, what) for script, args, what, tuning in plan if not (skip_tuning and tuning)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "data.csv", help="path to the IndPenSim CSV")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="reuse the committed CV results instead of re-running the grid searches")
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"Missing {args.data}. Download the IndPenSim CSV from "
                         "https://doi.org/10.17632/pdnjz7zz5x.1 and save it as data.csv in this folder.")

    plan = steps(args.data, args.skip_tuning)
    start = time.time()
    for i, (script, script_args, what) in enumerate(plan, 1):
        print(f"\n{'#' * 90}\n# [{i}/{len(plan)}] python {' '.join([script, *script_args])}   ({what})\n{'#' * 90}",
              flush=True)
        step_start = time.time()
        result = subprocess.run([sys.executable, script, *script_args], cwd=HERE)
        if result.returncode != 0:
            raise SystemExit(f"\nStopped: {script} failed with exit code {result.returncode}.")
        print(f"\n[{i}/{len(plan)}] done in {(time.time() - step_start) / 60:.1f} min", flush=True)
    print(f"\nAll {len(plan)} steps finished in {(time.time() - start) / 60:.1f} min. "
          "Outputs: eda_output/, batch_split.csv, results/.")


if __name__ == "__main__":
    main()
