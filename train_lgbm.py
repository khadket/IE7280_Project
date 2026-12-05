"""LightGBM: choose settings by stratified grouped CV on the training batches of a split.

Same inputs, target and folds as train_ridge.py (rules 1-2), without and with Fpaa (rule 6).
The grid covers what the proposal names: learning rate, leaves, minimum rows per leaf, L2
penalty and number of trees. Tree counts are scored from one fit: each model is grown to the
largest count and validated after its first k trees, which is exactly a k-tree model.
Test batches are not used here; they are scored once, in the final evaluation.
Run split_batches.py first.

Usage:
    python train_lgbm.py                     (main split; about 16 minutes on 12 cores)
    python train_lgbm.py --split secondary   (train on batches 1-60; results in results/secondary/)
"""
import time
from itertools import product
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from explore_data import section
from split_batches import N_FOLDS, SEED
from train_ridge import (FEATURE_SETS, SPLITS, TARGET, error_breakdown, load_training, parse_split,
                         results_dir, rmse)

HERE = Path(__file__).resolve().parent

GRID = {
    "learning_rate": [0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],         # 7 added after 15 came out best: check below the edge
    "min_child_samples": [20, 200, 1000],  # minimum rows per leaf
    "reg_lambda": [0, 1, 10],              # L2 penalty on leaf values
}
# On the secondary split, 7 leaves came out best at the edge of GRID, so 3 is tried there too.
# The main grid stays as it was: its test set had already been scored.
EXTRA = {"secondary": {"num_leaves": [3]}}
TREES = [50, 100, 200, 300, 400, 600, 800, 1000]
# Same models on every run: fixed seed, deterministic mode, no row or column subsampling
FIXED = {"random_state": SEED, "deterministic": True, "force_row_wise": True, "verbose": -1}


def make_model(params, n_trees=max(TREES)):
    return lgb.LGBMRegressor(n_estimators=n_trees, **params, **FIXED)


def settings(row):
    """Grid parameters and tree count from one row of the CV results."""
    return {k: type(GRID[k][0])(row[k]) for k in GRID}, int(row["n_trees"])


def grid_for(split):
    return {k: sorted(v + EXTRA.get(split, {}).get(k, [])) for k, v in GRID.items()}


def fold_data(train, fold):
    return train[train["cv_fold"] != fold], train[train["cv_fold"] == fold]


def cv_scores(train, features, grid):
    """Validation RMSE of every grid setting and tree count in every fold."""
    settings = [dict(zip(grid, values)) for values in product(*grid.values())]
    rows = []
    for i, params in enumerate(settings, 1):
        for fold in range(N_FOLDS):
            fit, val = fold_data(train, fold)
            model = make_model(params).fit(fit[features], fit[TARGET])
            for k in TREES:
                pred = model.predict(val[features], num_iteration=k)
                rows.append({**params, "n_trees": k, "fold": fold, "rmse": rmse((pred - val[TARGET]) ** 2)})
        if i % 9 == 0:
            print(f"  {i}/{len(settings)} settings done", flush=True)
    return pd.DataFrame(rows)


def tune(train, name, features, grid):
    section(f"LIGHTGBM, {name.upper()} ({len(features)} inputs)")
    print(f"Grid: {grid}, trees {TREES}")
    start = time.time()
    scores = cv_scores(train, features, grid)
    cv = (scores.groupby(list(GRID) + ["n_trees"])["rmse"].agg(cv_rmse="mean", cv_rmse_sd="std")
          .reset_index().sort_values("cv_rmse", ignore_index=True))
    cv.insert(0, "feature_set", name)
    print(f"Grid search took {(time.time() - start) / 60:.1f} min")
    print("\nTen best settings, CV RMSE (g/L), mean and SD over the 4 validation folds:")
    print(cv.head(10).drop(columns="feature_set").to_string(index=False, float_format="{:.3f}".format))

    params, n_trees = settings(cv.iloc[0])
    edge = " (the largest tree count: extend TREES)" if n_trees == max(TREES) else ""
    print(f"\nBest: {params}, {n_trees} trees{edge}")

    # Out-of-fold predictions at the best setting: where does the error come from?
    oof = pd.Series(index=train.index, dtype=float)
    for fold in range(N_FOLDS):
        fit, val = fold_data(train, fold)
        oof.loc[val.index] = make_model(params, n_trees).fit(fit[features], fit[TARGET]).predict(val[features])
    print(f"\nOut-of-fold RMSE at the best setting: {rmse((oof - train[TARGET]) ** 2):.3f} g/L")
    error_breakdown(train, oof)

    model = make_model(params, n_trees).fit(train[features], train[TARGET])
    gain = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=features, name=name)
    importance = gain / gain.sum()
    print(f"\nShare of total gain (how much each input reduces squared error), "
          f"refit on all {train['Batch_ID'].nunique()} training batches:")
    print(importance.sort_values(ascending=False).round(3).to_string())
    return cv, importance


def main():
    split = parse_split()
    train = load_training(split)
    print(f"Split '{split}' ({SPLITS[split]}). Training: {train['Batch_ID'].nunique()} batches, {len(train):,} rows")
    results = [tune(train, name, features, grid_for(split)) for name, features in FEATURE_SETS.items()]
    out = results_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([cv for cv, _ in results]).to_csv(out / "lgbm_cv.csv", index=False)
    pd.concat([imp for _, imp in results], axis=1).to_csv(out / "lgbm_importance.csv")
    print(f"\nSaved {(out / 'lgbm_cv.csv').relative_to(HERE)} and {(out / 'lgbm_importance.csv').relative_to(HERE)}")


if __name__ == "__main__":
    main()
