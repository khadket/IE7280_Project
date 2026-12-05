"""Final evaluation: fit both models on a split's training batches and score its test batches once.

Settings are the lowest-CV-RMSE rows saved by train_ridge.py and train_lgbm.py for the same
split; nothing here is tuned on the test batches. Runs without and with Fpaa (rule 6). Reports
test RMSE, MAE and R2, per-batch RMSE compared by a paired Wilcoxon signed-rank test, and error
up to vs after the titer peak in declining batches. Saves the predictions for the figures.
Run train_ridge.py and train_lgbm.py first, with the same --split.

Usage:
    python evaluate.py                     (main split: 72 train, 18 test batches)
    python evaluate.py --split secondary   (train on batches 1-60, test on APC batches 61-90)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from explore_data import section
from split_batches import DECLINE_G_L
from train_lgbm import make_model, settings
from train_ridge import FEATURE_SETS, SPLITS, TARGET, error_breakdown, load_split, parse_split, results_dir, rmse

HERE = Path(__file__).resolve().parent
MODELS = {"ridge": "Ridge", "lgbm": "LightGBM"}


def best_settings(name, out):
    """Lowest-CV-RMSE row per feature set from <out>/<name>_cv.csv."""
    cv = pd.read_csv(out / f"{name}_cv.csv")
    return cv.loc[cv.groupby("feature_set")["cv_rmse"].idxmin()].set_index("feature_set")


def fit_models(train, features, ridge_row, lgbm_row):
    params, n_trees = settings(lgbm_row)
    print(f"Ridge alpha {ridge_row['alpha']:g} (CV RMSE {ridge_row['cv_rmse']:.3f}); "
          f"LightGBM {params}, {n_trees} trees (CV RMSE {lgbm_row['cv_rmse']:.3f})")
    models = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=ridge_row["alpha"])),
              "lgbm": make_model(params, n_trees)}
    return {m: model.fit(train[features], train[TARGET]) for m, model in models.items()}


def compare_batches(test, preds):
    """Per-batch RMSE of each model and a paired Wilcoxon signed-rank test of the difference."""
    per_batch = pd.DataFrame({m: ((preds[m] - test[TARGET]) ** 2).groupby(test["Batch_ID"]).agg(rmse)
                              for m in MODELS})
    diff = per_batch["ridge"] - per_batch["lgbm"]
    w = stats.wilcoxon(per_batch["ridge"], per_batch["lgbm"])
    print(f"\nPer-batch RMSE (g/L): ridge median {per_batch['ridge'].median():.3f}, "
          f"LightGBM median {per_batch['lgbm'].median():.3f}")
    print(f"LightGBM is lower in {(diff > 0).sum()} of {len(diff)} batches; "
          f"median difference {diff.median():.3f} g/L")
    print(f"Paired Wilcoxon signed-rank test (two-sided): W = {w.statistic:g}, p = {w.pvalue:.2g}")
    return per_batch


def compare_with_main(per_batch, name):
    """Secondary split: on the APC batches that are also in the main test set, compare with the
    main-split models, which had APC batches in training."""
    path = results_dir("main") / "test_per_batch.csv"
    if not path.exists():
        print("\nRun evaluate.py (main split) first for the comparison with APC-trained models.")
        return
    main = pd.read_csv(path)
    main = main[main["feature_set"] == name].set_index("Batch_ID")
    both = per_batch.index.intersection(main.index)
    print(f"\nSame {len(both)} APC batches {both.tolist()}, median per-batch RMSE (g/L), "
          f"trained with APC (main split) vs without (this split):")
    for m, label in MODELS.items():
        print(f"  {label:<9} {main.loc[both, f'rmse_{m}'].median():.2f} vs {per_batch.loc[both, m].median():.2f}")


def before_after_peak(test, preds):
    """RMSE and mean error (prediction - actual) up to vs after the titer peak, declining batches."""
    g = test.groupby("Batch_ID")[TARGET]
    declining = g.max() - g.last() > DECLINE_G_L
    peak_time = test.loc[g.idxmax()].set_index("Batch_ID")["Time"]
    if not declining.any():
        print("\nNo declining test batches: before/after-peak check skipped.")
        return
    d = test[test["Batch_ID"].map(declining)]
    phase = pd.Series(np.where(d["Time"] <= d["Batch_ID"].map(peak_time), "up to peak", "after peak"),
                      index=d.index, name="phase")
    print(f"\nDeclining test batches ({declining.sum()}): {declining.index[declining].tolist()}")
    table = {}
    for m, label in MODELS.items():
        err = preds[m][d.index] - d[TARGET]
        table[f"{label} RMSE"] = (err ** 2).groupby(phase).agg(rmse)
        table[f"{label} mean error"] = err.groupby(phase).mean()
    print(pd.DataFrame(table).loc[["up to peak", "after peak"]].round(3).to_string())


def main():
    split = parse_split()
    out = results_dir(split)
    df = load_split(split)
    train, test = df[df["role"] == "train"], df[df["role"] == "test"]
    print(f"Split '{split}' ({SPLITS[split]}). Train: {train['Batch_ID'].nunique()} batches, {len(train):,} rows. "
          f"Test: {test['Batch_ID'].nunique()} batches, {len(test):,} rows")
    ridge_best, lgbm_best = best_settings("ridge", out), best_settings("lgbm", out)

    predictions = test[["Batch_ID", "group", "Time", TARGET]].copy()
    metrics, per_batch_all = [], []
    for name, features in FEATURE_SETS.items():
        section(f"TEST SET, {name.upper()}")
        models = fit_models(train, features, ridge_best.loc[name], lgbm_best.loc[name])
        preds = {m: pd.Series(model.predict(test[features]), index=test.index) for m, model in models.items()}
        for m, label in MODELS.items():
            y, p = test[TARGET], preds[m]
            metrics.append({"feature_set": name, "model": label, "RMSE": rmse((p - y) ** 2),
                            "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)})
            predictions[f"{m} ({name})"] = p
        print()
        print(pd.DataFrame(metrics[-2:]).drop(columns="feature_set").to_string(index=False, float_format="{:.3f}".format))
        for m, label in MODELS.items():
            print(f"\n{label} RMSE by strategy and batch type (g/L):")
            error_breakdown(test, preds[m])
        per_batch = compare_batches(test, preds)
        per_batch_all.append(per_batch.add_prefix("rmse_").assign(feature_set=name))
        if split == "secondary":
            compare_with_main(per_batch, name)
        before_after_peak(test, preds)

    pd.DataFrame(metrics).to_csv(out / "test_metrics.csv", index=False)
    pd.concat(per_batch_all).to_csv(out / "test_per_batch.csv")
    predictions.to_csv(out / "test_predictions.csv", index=False)
    print(f"\nSaved test_metrics.csv, test_per_batch.csv and test_predictions.csv to {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
