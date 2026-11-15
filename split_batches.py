"""Fix the batch-level train/test splits and CV folds used by every model (rules 1-2 in CLAUDE.md).

Main split: 18 test batches, 6 drawn at random from each control strategy with a fixed
seed; the other 72 batches are for training and tuning. Secondary split: train on
recipe and operator batches (1-60), test on APC batches (61-90).
Each split's training batches are divided into CV folds with StratifiedGroupKFold: every
batch stays in one fold and every fold gets the same mix of strategies.
Everything is saved to batch_split.csv, which later scripts read instead of drawing their own.
Reads the tables explore_data.py saves (run that first).

Usage:
    python split_batches.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from check_data import GROUPS, load
from explore_data import section

HERE = Path(__file__).resolve().parent
OUT = HERE / "batch_split.csv"

SEED = 42           # chosen once, before any modeling; never re-drawn to get a different test set
TEST_PER_GROUP = 6
N_FOLDS = 4         # 72 training batches -> validation folds of 18 batches, 6 per strategy, like the test set
DECLINE_G_L = 2.0   # peak minus final titer above this counts as a decline (threshold used in the proposal)


def draw_split():
    rng = np.random.default_rng(SEED)
    rows = []
    for name, ids in GROUPS.items():
        test = set(rng.choice(list(ids), size=TEST_PER_GROUP, replace=False).tolist())
        rows += [{"Batch_ID": b, "group": name,
                  "main_split": "test" if b in test else "train",
                  "secondary_split": "test" if b >= 61 else "train"} for b in ids]
    return pd.DataFrame(rows)


def assign_folds(split, df, split_col):
    """CV fold (0 to N_FOLDS-1) of each training batch in split_col; test batches get -1."""
    train_ids = split.loc[split[split_col] == "train", "Batch_ID"]
    rows = df[df["Batch_ID"].isin(train_ids)]
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    fold = {}
    for i, (_, val) in enumerate(cv.split(rows, rows["group"], groups=rows["Batch_ID"])):
        fold.update(dict.fromkeys(rows["Batch_ID"].iloc[val].unique(), i))
    return split["Batch_ID"].map(fold).fillna(-1).astype(int)


def fold_table(b, split_col, fold_col):
    t = b[b[split_col] == "train"]
    table = pd.crosstab(t[fold_col], t["group"])
    table = table[[name for name in GROUPS if name in table.columns]]
    table["rows"] = t.groupby(fold_col)["rows"].sum()
    return table


def report(split, df):
    g = df.groupby("Batch_ID")["P"]
    batch = pd.DataFrame({"rows": g.size(), "final_P": g.last(), "declines": g.max() - g.last() > DECLINE_G_L})
    b = split.set_index("Batch_ID").join(batch)

    section(f"MAIN SPLIT (seed {SEED}, {TEST_PER_GROUP} test batches per strategy)")
    for name in GROUPS:
        test_ids = b.index[(b["group"] == name) & (b["main_split"] == "test")].tolist()
        print(f"{name:<18} test batches: {test_ids}")
    summary = b.groupby(["group", "main_split"], sort=False).agg(
        batches=("rows", "size"),
        rows=("rows", "sum"),
        declining=("declines", "sum"),
        final_P_mean=("final_P", "mean"),
        final_P_sd=("final_P", "std"),
    )
    print(f"\nDeclining = peak P - final P > {DECLINE_G_L} g/L. Final P in g/L.")
    print(summary.round(2).to_string())
    totals = b.groupby("main_split")[["rows", "declines"]].sum()
    print(f"\nTotal: train {totals.loc['train', 'rows']:,} rows, test {totals.loc['test', 'rows']:,} rows")
    print(f"\nCV folds of the 72 training batches (batches per strategy in each validation fold):")
    print(fold_table(b, "main_split", "main_cv_fold").to_string())

    section("SECONDARY SPLIT (train 1-60, test 61-90)")
    print(b.groupby("secondary_split").agg(batches=("rows", "size"), rows=("rows", "sum")).to_string())
    print(f"\nCV folds of the 60 training batches:")
    print(fold_table(b, "secondary_split", "secondary_cv_fold").to_string())


def main():
    df, _ = load()
    split = draw_split()
    assert sorted(split["Batch_ID"]) == sorted(df["Batch_ID"].unique()), "split must cover batches 1-90 exactly"
    split["main_cv_fold"] = assign_folds(split, df, "main_split")
    split["secondary_cv_fold"] = assign_folds(split, df, "secondary_split")
    report(split, df)
    split.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
