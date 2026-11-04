"""Charts for the IndPenSim dataset, built from the tables explore_data.py saves.

Run explore_data.py first (it does the slow pass over the 2.5 GB CSV). This script
only reads the small files in eda_output/ and finishes in seconds.

Usage:
    python make_plots.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from explore_data import ID_COLS

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "eda_output"
FIG_DIR = DATA_DIR / "figures"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Batch group -> categorical color, in a fixed order so a group keeps its color in every chart
GROUPS = {
    "Recipe driven": "#2a78d6",
    "Operator controlled": "#eb6834",
    "Raman (PAT) control": "#1baf7a",
    "Faulty": "#eda100",
}

PROCESS_VARS = {
    "Fs": "Sugar feed rate (L/h)",
    "Fpaa": "PAA flow (L/h)",
    "Fg": "Aeration rate (L/h)",
    "S": "Substrate (g/L, log scale)",
    "DO2": "Dissolved oxygen (mg/L)",
    "pH": "pH",
    "T": "Temperature (K)",
    "OUR": "Oxygen uptake rate (g/min)",
    "CO2outgas": "CO2 in off-gas (%)",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "figure.titlesize": 13, "figure.titleweight": "semibold",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def load():
    paths = {n: DATA_DIR / f"{n}.csv" for n in ("process_variables", "batch_summary", "raman_summary")}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"Missing {missing} in {DATA_DIR}. Run explore_data.py first.")
    df = pd.read_csv(paths["process_variables"])
    batches = pd.read_csv(paths["batch_summary"], index_col="Batch_ID")
    raman = pd.read_csv(paths["raman_summary"])

    group = np.select(
        [batches["Fault_ref"] > 0, batches["PAT_ref"] == 2, batches["Control_ref"] == 1],
        ["Faulty", "Raman (PAT) control", "Operator controlled"],
        default="Recipe driven",
    )
    batches["group"] = pd.Categorical(group, categories=list(GROUPS), ordered=True)
    df["group"] = df["Batch_ID"].map(batches["group"])
    return df, batches, raman


def median_trajectory(sub, col, min_share=0.5):
    """Median across batches at each time point, kept only while at least min_share of
    the batches are still running (batches end at different times, so the tail is noisy)."""
    g = sub.groupby(sub["Time"].round(1))[col]
    med = g.median()
    return med[g.count() >= min_share * sub["Batch_ID"].nunique()]


def batch_range(ids):
    return f"batches {ids.min():.0f}–{ids.max():.0f}"


def compact(x, _pos=None):
    for div, suffix in ((1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:g}{suffix}"
    return f"{x:g}"


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(HERE)}")


def penicillin_trajectories(df):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharex=True, sharey=True, layout="constrained")
    for ax, (name, color) in zip(axes, GROUPS.items()):
        sub = df[df["group"] == name]
        for _, b in sub.groupby("Batch_ID"):
            ax.plot(b["Time"], b["P"], color=AXIS, lw=0.6)
        med = median_trajectory(sub, "P")
        ax.plot(med.index, med.values, color=color)
        ax.set_title(f"{name}  ·  {batch_range(sub['Batch_ID'])}")
        ax.set_xlabel("Time (h)")
    axes[0].set_ylabel("Penicillin (g/L)")
    fig.suptitle("Penicillin concentration over time", x=0, ha="left")
    fig.text(0, -0.04, "Gray: individual batches. Color: median across batches, shown while at least "
             "half of the group's batches are still running.",
             color=INK_2, fontsize=9)
    save(fig, "1_penicillin_over_time.png")


def final_penicillin(batches):
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    rng = np.random.default_rng(0)
    labels = []
    for i, (name, color) in enumerate(GROUPS.items()):
        sub = batches[batches["group"] == name]
        vals = sub["final_P_g_L"]
        ax.scatter(vals, i + rng.uniform(-0.15, 0.15, len(vals)), s=36, color=color,
                   edgecolor=SURFACE, linewidth=1, zorder=3)
        med = vals.median()
        ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, zorder=4)
        ax.annotate(f"median {med:.1f}", (med, i - 0.3), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", color=INK_2, fontsize=8)
        labels.append(f"{name}\n{batch_range(sub.index)}")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, batches["final_P_g_L"].max() * 1.05)
    ax.set_xlabel("Penicillin concentration at end of batch (g/L)")
    ax.set_title("Final penicillin concentration by batch group (one dot per batch)")
    save(fig, "2_final_penicillin_by_group.png")


def process_trajectories(df):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), sharex=True, layout="constrained")
    for ax, (col, label) in zip(axes.flat, PROCESS_VARS.items()):
        for name, color in GROUPS.items():
            med = median_trajectory(df[df["group"] == name], col)
            ax.plot(med.index, med.values, color=color, label=name)
        if col == "S":
            ax.set_yscale("log")
        ax.set_title(label)
    for ax in axes[-1]:
        ax.set_xlabel("Time (h)")
    fig.suptitle("Process variables over time (median across batches in each group)", x=0, ha="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "3_process_variables_over_time.png")


def correlation_heatmap(df):
    cols = [c for c in df.columns if c not in ID_COLS + ["group"] and df[c].nunique() > 1]
    corr = df[cols].corr()
    corr.to_csv(FIG_DIR / "correlation_matrix.csv")  # the numbers behind the heatmap

    cmap = LinearSegmentedColormap.from_list(
        "blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e34948", "#a4262a"])
    fig, ax = plt.subplots(figsize=(9.5, 8.5), layout="constrained")
    mesh = ax.pcolormesh(corr, cmap=cmap, vmin=-1, vmax=1, edgecolors=SURFACE, linewidth=1)
    ticks = np.arange(len(cols)) + 0.5
    ax.set_xticks(ticks, cols, rotation=90)
    ax.set_yticks(ticks, cols)
    ax.tick_params(length=0, labelcolor=INK_2)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.6, label="Pearson correlation")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(color=AXIS, labelcolor=MUTED)
    ax.set_title("Correlation between process variables (all rows pooled)")
    save(fig, "4_correlation_heatmap.png")


def raman_spectrum(raman):
    r = raman.sort_values("wavelength")
    color = GROUPS["Recipe driven"]
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.fill_between(r["wavelength"], r["mean"] - r["std"], r["mean"] + r["std"],
                    color=color, alpha=0.1, linewidth=0)
    ax.plot(r["wavelength"], r["mean"], color=color)
    ax.yaxis.set_major_formatter(FuncFormatter(compact))
    ax.set_xlim(r["wavelength"].min(), r["wavelength"].max())
    ax.set_xlabel("Raman shift (cm$^{-1}$, from the column headers)")
    ax.set_ylabel("Intensity")
    ax.set_title("Mean Raman spectrum across all recorded rows (band: ±1 standard deviation)")
    save(fig, "5_raman_mean_spectrum.png")


def main():
    df, batches, raman = load()
    FIG_DIR.mkdir(exist_ok=True)
    print(f"Writing figures to {FIG_DIR}")
    penicillin_trajectories(df)
    final_penicillin(batches)
    process_trajectories(df)
    correlation_heatmap(df)
    raman_spectrum(raman)


if __name__ == "__main__":
    main()
