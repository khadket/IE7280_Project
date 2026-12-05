"""Ridge baseline: choose alpha by stratified grouped CV on the training batches of a split.

Uses the folds saved in batch_split.csv, so LightGBM is tuned on exactly the same folds.
Runs twice, without and with Fpaa (rule 6). The scaler sits inside the pipeline, so in every
fold it is fit on that fold's training batches only (rule 7).
Test batches are not used here; they are scored once, in the final evaluation.
Run split_batches.py first.

Usage:
    python train_ridge.py                     (main split: 72 training batches)
    python train_ridge.py --split secondary   (train on batches 1-60; results in results/secondary/)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from check_data import GROUPS, load
from explore_data import section
from split_batches import DECLINE_G_L

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

FEATURES = ["Time", "Fs", "Fa", "Fb", "Fc", "Fh", "DO2", "Wt", "pH", "T", "CO2outgas", "O2", "OUR", "CER"]
FEATURE_SETS = {"without Fpaa": FEATURES, "with Fpaa": FEATURES + ["Fpaa"]}
TARGET = "P"
# Ridge's penalty alpha * sum(w^2) is not scaled by the number of rows. With standardized inputs it
# competes with X'X, whose diagonal equals the number of training rows (~61,000 per fold), so the
# grid must reach well past that to span everything from no shrinkage to heavy shrinkage.
ALPHAS = np.logspace(-2, 7, 19)


SPLITS = {"main": "72 training batches, 18 held-out test batches (6 per strategy)",
          "secondary": "train on recipe and operator batches 1-60, test on APC batches 61-90"}


def parse_split():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="main",
                        help="; ".join(f"{k}: {v}" for k, v in SPLITS.items()))
    return parser.parse_args().split


def results_dir(split):
    """Main-split results go in results/, secondary-split results in results/secondary/."""
    return OUT_DIR if split == "main" else OUT_DIR / split


def load_split(split="main"):
    """Batches 1-90 with this split's train/test label ('role') and CV fold ('cv_fold', -1 = test)."""
    df, _ = load()
    cols = {f"{split}_split": "role", f"{split}_cv_fold": "cv_fold"}
    splits = pd.read_csv(HERE / "batch_split.csv")[["Batch_ID", *cols]].rename(columns=cols)
    return df.merge(splits, on="Batch_ID")


def load_training(split="main"):
    df = load_split(split)
    return df[df["role"] == "train"].reset_index(drop=True)


def rmse(sq_err):
    return np.sqrt(sq_err.mean())


def error_breakdown(df, pred):
    """Print RMSE by control strategy and for declining vs other batches."""
    err = pd.DataFrame({"group": df["group"], "Batch_ID": df["Batch_ID"], "sq": (pred - df[TARGET]) ** 2})
    g = df.groupby("Batch_ID")[TARGET]
    declines = g.max() - g.last() > DECLINE_G_L
    err["batch_type"] = err["Batch_ID"].map(declines).map({True: "declining", False: "not declining"})
    by_group = err.groupby("group")["sq"].agg(rmse)
    print(by_group.reindex([name for name in GROUPS if name in by_group.index]).round(3).to_string())
    print(err.groupby("batch_type")["sq"].agg(rmse).round(3).to_string())


def tune(train, name, features):
    X, y = train[features], train[TARGET]
    folds = PredefinedSplit(train["cv_fold"])
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS},
                          scoring="neg_root_mean_squared_error", cv=folds)
    search.fit(X, y)
    best = search.best_params_["ridge__alpha"]

    section(f"RIDGE, {name.upper()} ({len(features)} inputs)")
    cv = pd.DataFrame({"feature_set": name, "alpha": ALPHAS,
                       "cv_rmse": -search.cv_results_["mean_test_score"],
                       "cv_rmse_sd": search.cv_results_["std_test_score"]})
    print("CV RMSE (g/L), mean and SD over the 4 validation folds:")
    print(cv[["alpha", "cv_rmse", "cv_rmse_sd"]].to_string(index=False, formatters={"alpha": "{:g}".format},
                                                           float_format="{:.3f}".format))
    edge = {ALPHAS[0]: " (smallest in the grid: shrinkage does not help; smaller alphas only approach "
                       "plain least squares)",
            ALPHAS[-1]: " (largest in the grid: widen it)"}.get(best, "")
    print(f"\nBest alpha: {best:g}{edge}")

    # Out-of-fold predictions at the best alpha: where does the error come from?
    oof = cross_val_predict(search.best_estimator_, X, y, cv=folds)
    print(f"\nOut-of-fold RMSE at the best alpha: {rmse((oof - y) ** 2):.3f} g/L")
    error_breakdown(train, oof)

    coefs = pd.Series(search.best_estimator_[-1].coef_, index=features, name=name)
    print(f"\nCoefficients (g/L per 1 SD of input), refit on all {train['Batch_ID'].nunique()} training batches:")
    print(coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3).to_string())
    return cv, coefs


def main():
    split = parse_split()
    train = load_training(split)
    print(f"Split '{split}' ({SPLITS[split]}). Training: {train['Batch_ID'].nunique()} batches, {len(train):,} rows")
    results = [tune(train, name, features) for name, features in FEATURE_SETS.items()]
    out = results_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([cv for cv, _ in results]).to_csv(out / "ridge_cv.csv", index=False)
    pd.concat([c for _, c in results], axis=1).to_csv(out / "ridge_coefficients.csv")
    print(f"\nSaved {(out / 'ridge_cv.csv').relative_to(HERE)} and {(out / 'ridge_coefficients.csv').relative_to(HERE)}")


if __name__ == "__main__":
    main()
