"""Figures of the final test-set results, built from the files evaluate.py saves.

Shows the models without Fpaa, the main comparison (with Fpaa every test metric moves by
less than 0.1 g/L). Batches for the trajectory figure are picked by a fixed rule, not by eye:
per strategy, the batch closest to that strategy's median LightGBM RMSE, plus the declining
batch with the largest drop. A second figure shows all 18 test batches.
Run evaluate.py first.

Usage:
    python plot_results.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from check_data import GROUPS
from make_plots import AXIS, INK, INK_2, MUTED, SURFACE  # importing it also applies the shared chart style
from split_batches import DECLINE_G_L

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG_DIR = RESULTS / "figures"

FEATURE_SET = "without Fpaa"
# Violet and red are not used for the batch groups in make_plots.py, so a model never looks like
# a strategy. The pair passes the dataviz palette checks (colorblind dE 26, normal-vision dE 33).
MODELS = {"ridge": ("Ridge", "#6a4ce2"), "lgbm": ("LightGBM", "#ec4647")}
TIE_G_L = 0.05  # per-batch RMSEs closer than this count as a tie in the per-batch chart


def load():
    path = RESULTS / "test_predictions.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run evaluate.py first.")
    pred = pd.read_csv(path).rename(columns={f"{m} ({FEATURE_SET})": m for m in MODELS})
    metrics = pd.read_csv(RESULTS / "test_metrics.csv")
    metrics = metrics[metrics["feature_set"] == FEATURE_SET].set_index("model")
    return pred, metrics


def batch_table(pred):
    """Per test batch: RMSE of each model, strategy, titer drop after the peak, peak time."""
    g = pred.groupby("Batch_ID")
    t = pd.DataFrame({m: ((pred[m] - pred["P"]) ** 2).groupby(pred["Batch_ID"]).mean() ** 0.5 for m in MODELS})
    t["group"] = g["group"].first()
    t["drop"] = g["P"].max() - g["P"].last()
    t["declines"] = t["drop"] > DECLINE_G_L
    t["peak_time"] = pred.loc[g["P"].idxmax()].set_index("Batch_ID")["Time"]
    return t


def short(group):
    first = group.split()[0]
    return first if first.isupper() else first.lower()


def sci(p):
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"{mantissa} × 10$^{{{int(exponent)}}}$"


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(HERE)}")


def model_handles():
    return [plt.Line2D([], [], color=INK, lw=1.8, label="Actual")] + \
           [plt.Line2D([], [], color=color, lw=1.4, label=label) for label, color in MODELS.values()]


def parity(pred, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharex=True, sharey=True, layout="constrained")
    values = pred[["P", *MODELS]]
    lo, hi = min(0, values.min().min()), values.max().max() * 1.03
    for ax, (m, (label, color)) in zip(axes, MODELS.items()):
        ax.scatter(pred["P"], pred[m], s=1.5, color=color, alpha=0.25, linewidth=0, rasterized=True)
        ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8)
        r = metrics.loc[label]
        ax.set_title(f"{label}  ·  RMSE {r['RMSE']:.3f} g/L  ·  R² {r['R2']:.3f}")  # 3 decimals, as in the report's table
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="Actual titer (g/L)")
    axes[0].set_ylabel("Predicted titer (g/L)")
    fig.suptitle(f"Predicted vs actual titer, 18 test batches ({len(pred):,} samples)", x=0, ha="left")
    fig.text(0, -0.03, "One dot per 0.2 h sample. Black line: perfect prediction. Models without Fpaa.",
             color=INK_2, fontsize=9)
    save(fig, "parity.png")


def per_batch(t):
    t = t.assign(group=pd.Categorical(t["group"], categories=list(GROUPS), ordered=True))
    t = t.sort_values(["group", "ridge"])
    y = np.arange(len(t)) + 0.8 * t["group"].cat.codes.to_numpy()  # a gap between strategies
    w = stats.wilcoxon(t["ridge"], t["lgbm"])
    tie = (t["ridge"] - t["lgbm"]).abs() < TIE_G_L
    wins, ties = ((t["lgbm"] < t["ridge"]) & ~tie).sum(), tie.sum()

    fig, ax = plt.subplots(figsize=(7.5, 5.6), layout="constrained")
    ax.hlines(y, t[list(MODELS)].min(axis=1), t[list(MODELS)].max(axis=1), color=AXIS, lw=1.2, zorder=2)
    for m, (label, color) in MODELS.items():
        ax.scatter(t[m], y, s=42, color=color, edgecolor=SURFACE, linewidth=1, zorder=3, label=label)
    labels = [f"{b}  (declining)" if dec else f"{b}" for b, dec in zip(t.index, t["declines"])]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    for name in GROUPS:
        top = y[(t["group"] == name).to_numpy()].min()
        ax.text(0, top - 0.75, name, transform=ax.get_yaxis_transform(), color=INK, fontsize=9,
                fontweight="semibold")
    # Where the two dots coincide, say so: otherwise the dot drawn on top hides the other
    for yi, (_, row) in zip(y, t.iterrows()):
        if abs(row["ridge"] - row["lgbm"]) < TIE_G_L:
            ax.annotate(f"tie: ridge {row['ridge']:.3f}, LightGBM {row['lgbm']:.3f}",
                        (row[list(MODELS)].max(), yi), xytext=(9, 0), textcoords="offset points",
                        va="center", color=INK_2, fontsize=8)
    ax.set_ylim(y.max() + 0.8, y.min() - 1.4)  # inverted: first batch on top, room for its group label
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, t[list(MODELS)].max().max() * 1.08)
    ax.set_xlabel("RMSE on the batch (g/L)")
    ax.set_ylabel("Test batch")
    ax.legend(loc="lower right")
    tie_ids = ", ".join(str(b) for b in t.index[tie])
    tied = f", {ties} practical tie{'s' if ties > 1 else ''} (batch {tie_ids})" if ties else ""
    ax.set_title(f"Per-batch test RMSE: {wins} clear LightGBM wins{tied}\n"
                 f"Paired Wilcoxon signed-rank test over {len(t)} batches: p = {sci(w.pvalue)}")
    save(fig, "per_batch_rmse.png")


def select_batches(t):
    """Per strategy, the batch closest to its median LightGBM RMSE; then the declining batch with
    the largest drop, if not already chosen."""
    chosen = []
    for name in GROUPS:
        s = t.loc[t["group"] == name, "lgbm"]
        chosen.append(int((s - s.median()).abs().idxmin()))
    hardest = t[t["declines"]].sort_values("drop", ascending=False).index
    chosen.append(int(next(b for b in hardest if b not in chosen)))
    return chosen


def trajectories(pred, t, batches, ncols, figsize, name, title):
    nrows = -(-len(batches) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, b in zip(axes.flat, batches):
        d, row = pred[pred["Batch_ID"] == b], t.loc[b]
        if row["declines"]:
            ax.axvline(row["peak_time"], color=AXIS, lw=0.8, zorder=0)
            ax.text(row["peak_time"], 0.03, " peak", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8)
        ax.plot(d["Time"], d["P"], color=INK, lw=1.8)
        for m, (label, color) in MODELS.items():
            ax.plot(d["Time"], d[m], color=color, lw=1.1)
        ax.set_title(f"Batch {b}  ·  {short(row['group'])}{'  ·  declining' if row['declines'] else ''}")
        ax.text(0.03, 0.97, f"RMSE  ridge {row['ridge']:.2f}  ·  LightGBM {row['lgbm']:.2f}",
                transform=ax.transAxes, va="top", color=MUTED, fontsize=8)
    for ax in axes.flat[len(batches):]:
        ax.set_visible(False)
    shown = pred[pred["Batch_ID"].isin(batches)][["P", *MODELS]]
    axes[0, 0].set_ylim(shown.min().min() - 1, shown.max().max() * 1.2)  # headroom for the RMSE text
    for ax in axes[-1]:
        ax.set_xlabel("Time (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Titer (g/L)")
    fig.suptitle(title, x=0, ha="left")
    fig.legend(handles=model_handles(), loc="outside lower center", ncol=3)
    save(fig, name)


def main():
    pred, metrics = load()
    FIG_DIR.mkdir(exist_ok=True)
    t = batch_table(pred)
    print(f"Writing figures to {FIG_DIR.relative_to(HERE)}")
    parity(pred, metrics)
    per_batch(t)
    chosen = select_batches(t)
    print(f"  selected batches: {chosen} (median-RMSE batch per strategy, then the largest decline)")
    trajectories(pred, t, chosen, 2, (9, 6.2), "trajectories_selected.png",
                 "Titer over time, selected test batches (models without Fpaa)")
    all_batches = [b for name in GROUPS for b in sorted(t.index[t["group"] == name])]
    trajectories(pred, t, all_batches, 6, (15, 7.5), "trajectories_all_test.png",
                 "Titer over time, all 18 test batches (rows: recipe, operator, APC; models without Fpaa)")


if __name__ == "__main__":
    main()
