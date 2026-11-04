"""Exploratory data analysis for the IndPenSim penicillin fermentation dataset (data.csv).

The file is ~2.5 GB, so it is read in chunks: the process variables are kept in
memory, while the Raman spectrum columns are only summarised on the fly.

Usage:
    py -3.12 explore_data.py [path/to/data.csv]
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data.csv"
OUT_DIR = HERE / "eda_output"
CHUNK_ROWS = 5000

# Identifier / label columns, excluded from correlation analysis
ID_COLS = ["Batch_ref", "Batch_ID", "Control_ref", "PAT_ref", "Fault_ref", "Fault_flag", "raman_recorded"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.float_format", "{:.4g}".format)


def section(title):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def read_columns(path):
    """Return the header as a list of column names, repaired to match the data rows.

    One header name contains unquoted commas
    ("1- No Raman spec, 1-Raman spec recorded,2-PAT control(PAT_ref:PAT ref)"),
    so the raw header has more fields than each data row. Merge the pieces back together.
    """
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
        n_fields = len(f.readline().split(","))
    extra = len(header) - n_fields
    if extra > 0:
        i = next(k for k, name in enumerate(header) if name.startswith("1- No Raman spec"))
        header[i:i + extra + 1] = [",".join(header[i:i + extra + 1])]
    if len(header) != n_fields:
        raise ValueError(f"Header has {len(header)} columns but data rows have {n_fields}")
    return header


def short_name(name):
    """'Aeration rate(Fg:L/h)' -> 'Fg'; names without a code are cleaned up instead."""
    m = re.search(r"\(([^:()]+):", name)
    if m:
        return m.group(1).strip()
    return re.sub(r"\W+", "_", name.split("(")[0].strip())


def load(path):
    """Read the CSV in chunks. Returns (process DataFrame, Raman summary DataFrame, column map)."""
    full_names = read_columns(path)
    names = [short_name(c) for c in full_names]
    columns = pd.DataFrame({"short_name": names, "full_name": full_names})
    raman_cols = [n for n in names if n.isdigit()]
    process_cols = [n for n in names if not n.isdigit()]

    n_wl = len(raman_cols)
    r_sum, r_sq, r_cnt = np.zeros(n_wl), np.zeros(n_wl), np.zeros(n_wl)
    r_min, r_max = np.full(n_wl, np.nan), np.full(n_wl, np.nan)
    parts = []

    t0 = time.time()
    reader = pd.read_csv(path, header=None, skiprows=1, names=names,
                         dtype={c: "float32" for c in raman_cols}, chunksize=CHUNK_ROWS)
    for chunk in reader:
        spectra = chunk[raman_cols].to_numpy()
        recorded = np.nan_to_num(spectra).any(axis=1)  # an all-zero row means no spectrum was taken
        rec = spectra[recorded].astype(np.float64)
        if len(rec):
            r_sum += np.nansum(rec, axis=0)
            r_sq += np.nansum(rec ** 2, axis=0)
            r_cnt += (~np.isnan(rec)).sum(axis=0)
            r_min = np.fmin(r_min, np.fmin.reduce(rec, axis=0))
            r_max = np.fmax(r_max, np.fmax.reduce(rec, axis=0))
        parts.append(chunk[process_cols].assign(raman_recorded=recorded))
        rows = sum(len(p) for p in parts)
        print(f"  read {rows:>9,} rows  ({time.time() - t0:5.0f} s)", end="\r", flush=True)
    print()

    df = pd.concat(parts, ignore_index=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = r_sum / r_cnt
        std = np.sqrt(np.maximum(r_sq / r_cnt - mean ** 2, 0))
    raman = pd.DataFrame({"wavelength": np.array(raman_cols, dtype=int), "mean": mean, "std": std,
                          "min": r_min, "max": r_max, "n_values": r_cnt.astype(int)})
    return df, raman, columns


def overview(df, raman, columns):
    section("1. FILE OVERVIEW")
    n_process = len(columns) - len(raman)
    print(f"File:    {CSV_PATH}  ({CSV_PATH.stat().st_size / 1e9:.2f} GB)")
    print(f"Rows:    {len(df):,}")
    print(f"Columns: {len(columns):,}  = {n_process} process variables + {len(raman)} Raman wavelengths "
          f"({raman['wavelength'].max()} -> {raman['wavelength'].min()})")
    print(f"Memory of process variables in pandas: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")


def process_variables(df, columns):
    section("2. PROCESS VARIABLES: names, missing values, summary statistics")
    cols = [c for c in df.columns if c != "raman_recorded"]
    full = columns.set_index("short_name")["full_name"]
    summary = df[cols].describe().T
    summary.insert(0, "missing_%", df[cols].isna().mean() * 100)
    summary.insert(1, "n_unique", df[cols].nunique())
    summary.insert(0, "full_name", full.reindex(cols))
    print(summary.drop(columns="full_name").to_string())

    print("\nColumn name key (short -> full):")
    print(full.reindex(cols).to_string())

    constant = summary.index[summary["n_unique"] <= 1].tolist()
    print(f"\nConstant columns: {constant or 'none'}")
    sparse = summary[summary["missing_%"] > 50]["missing_%"]
    if len(sparse):
        print("Mostly-missing columns (likely offline lab measurements, sampled infrequently):")
        print(sparse.round(1).to_string())
    return summary


def batch_structure(df):
    section("3. BATCH STRUCTURE")
    df = df.sort_values(["Batch_ID", "Time"])
    g = df.groupby("Batch_ID")
    print(f"Number of batches: {g.ngroups}")

    sizes = g.size()
    print(f"Rows per batch: min {sizes.min()}, median {sizes.median():.0f}, max {sizes.max()}")
    dt = g["Time"].diff().dropna().round(4).value_counts()
    print(f"Sampling interval (h) -> count:\n{dt.head().to_string()}")

    varying = g[["Batch_ref", "Control_ref", "PAT_ref"]].nunique().max()
    if (varying > 1).any():
        print(f"Note: these label columns change within a batch: {varying[varying > 1].index.tolist()}")

    batches = pd.DataFrame({
        "rows": sizes,
        "duration_h": g["Time"].max(),
        "Batch_ref": g["Batch_ref"].first(),
        "Control_ref": g["Control_ref"].first(),
        "PAT_ref": g["PAT_ref"].first(),
        "Fault_ref": g["Fault_ref"].max(),
        "fault_rows": g["Fault_flag"].sum(),
        "raman_recorded_%": g["raman_recorded"].mean() * 100,
        "final_P_g_L": g["P"].last(),
        "max_P_g_L": g["P"].max(),
    })
    print("\nPer-batch summary:")
    print(batches.to_string())

    print("\nBatches grouped by control mode / PAT mode / fault type:")
    groups = batches.groupby(["Control_ref", "PAT_ref", "Fault_ref"]).agg(
        n_batches=("rows", "size"),
        batch_ids=("rows", lambda s: f"{s.index.min():.0f}-{s.index.max():.0f}"),
        mean_duration_h=("duration_h", "mean"),
        mean_final_P=("final_P_g_L", "mean"),
        mean_raman_recorded_pct=("raman_recorded_%", "mean"),
    )
    print(groups.to_string())

    fault = df["Fault_flag"].value_counts().sort_index()
    print(f"\nFault_flag value counts (rows):\n{fault.to_string()}")
    return batches


def correlations(df):
    section("4. CORRELATION WITH PENICILLIN CONCENTRATION (P)")
    print("Pooled over all rows, so time trends within batches dominate; treat as a rough guide.")
    num = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    num = num.loc[:, num.nunique() > 1]
    corr = num.corrwith(num["P"]).drop("P").dropna()
    print(corr.sort_values(key=abs, ascending=False).head(15).to_string())


def raman_summary(df, raman):
    section("5. RAMAN SPECTRA")
    n_rec = int(df["raman_recorded"].sum())
    print(f"Rows with a recorded spectrum: {n_rec:,} of {len(df):,} ({n_rec / len(df):.1%})")
    print(f"Batches with any spectrum:     {df.loc[df['raman_recorded'], 'Batch_ID'].nunique()}")
    print(f"Mean intensity across wavelengths: min {raman['mean'].min():.4g}, max {raman['mean'].max():.4g}")
    print("\nWavelengths with the highest mean intensity:")
    print(raman.nlargest(5, "mean").to_string(index=False))
    print("\nWavelengths with the highest variability (std):")
    print(raman.nlargest(5, "std").to_string(index=False))


def main():
    print(f"Loading {CSV_PATH} ...")
    df, raman, columns = load(CSV_PATH)

    overview(df, raman, columns)
    summary = process_variables(df, columns)
    batches = batch_structure(df)
    correlations(df)
    raman_summary(df, raman)

    OUT_DIR.mkdir(exist_ok=True)
    columns.to_csv(OUT_DIR / "column_names.csv", index=False)
    summary.to_csv(OUT_DIR / "process_summary.csv")
    batches.to_csv(OUT_DIR / "batch_summary.csv")
    raman.to_csv(OUT_DIR / "raman_summary.csv", index=False)
    # Process variables only (no spectra): a much smaller file that is quick to reload
    df.to_csv(OUT_DIR / "process_variables.csv", index=False)
    section("OUTPUT")
    print(f"Saved tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
