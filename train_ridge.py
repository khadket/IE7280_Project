"""Ridge baseline: choose alpha by stratified grouped CV on the 72 main training batches.

Uses the folds saved in batch_split.csv (main_cv_fold), so LightGBM is tuned on exactly the
same folds. Runs twice, without and with Fpaa (rule 6). The scaler sits inside the pipeline,
so in every fold it is fit on that fold's training batches only (rule 7).
Test batches are not used here; they are scored once, in the final evaluation.
Run split_batches.py first.

Usage:
    python train_ridge.py
"""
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


def load_training():
    df, _ = load()
    split = pd.read_csv(HERE / "batch_split.csv")
    df = df.merge(split[["Batch_ID", "main_split", "main_cv_fold"]], on="Batch_ID")
    return df[df["main_split"] == "train"].reset_index(drop=True)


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
    folds = PredefinedSplit(train["main_cv_fold"])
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
    edge = " (at the edge of the grid: widen it)" if best in (ALPHAS[0], ALPHAS[-1]) else ""
    print(f"\nBest alpha: {best:g}{edge}")

    # Out-of-fold predictions at the best alpha: where does the error come from?
    oof = cross_val_predict(search.best_estimator_, X, y, cv=folds)
    print(f"\nOut-of-fold RMSE at the best alpha: {rmse((oof - y) ** 2):.3f} g/L")
    error_breakdown(train, oof)

    coefs = pd.Series(search.best_estimator_[-1].coef_, index=features, name=name)
    print("\nCoefficients (g/L per 1 SD of input), refit on all 72 training batches:")
    print(coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3).to_string())
    return cv, coefs


def main():
    train = load_training()
    print(f"Training: {train['Batch_ID'].nunique()} batches, {len(train):,} rows")
    results = [tune(train, name, features) for name, features in FEATURE_SETS.items()]
    OUT_DIR.mkdir(exist_ok=True)
    pd.concat([cv for cv, _ in results]).to_csv(OUT_DIR / "ridge_cv.csv", index=False)
    pd.concat([c for _, c in results], axis=1).to_csv(OUT_DIR / "ridge_coefficients.csv")
    print(f"\nSaved {(OUT_DIR / 'ridge_cv.csv').relative_to(HERE)} and "
          f"{(OUT_DIR / 'ridge_coefficients.csv').relative_to(HERE)}")


if __name__ == "__main__":
    main()
