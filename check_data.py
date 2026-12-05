"""Data checks done before any modeling.

Reads the tables explore_data.py saves (run that first) and prints the numbers needed
to choose the target and feature set, plus checks of the stated assumptions.
Main-analysis batches (1-90) only.

Usage:
    python check_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from explore_data import section

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "eda_output"

GROUPS = {"Recipe (1-30)": range(1, 31), "Operator (31-60)": range(31, 61), "APC (61-90)": range(61, 91)}
# The 14 on-line model inputs; Fpaa is added separately, with and without
FEATURES = ["Time", "Fs", "Fa", "Fb", "Fc", "Fh", "DO2", "Wt", "pH", "T", "CO2outgas", "O2", "OUR", "CER"]
METADATA = ["Batch_ID", "Batch_ref", "Control_ref", "PAT_ref", "Fault_ref", "Fault_flag"]
TARGETS = ["P", "P_offline"]
OFFLINE = ["PAA_offline", "NH3_offline", "X_offline", "Viscosity_offline"]
COLLINEAR = ["Time", "V", "CER", "CO2outgas", "Fg"]
SCHEDULE_NOTE = "excluded: same schedule in every batch, so it only encodes time"
RULE_NOTES = {
    "S": "excluded: not measured in the plant",
    "V": "excluded: not a plant measurement (Wt is used instead)",
    "Q": "excluded: not a plant measurement",
    "Fg": SCHEDULE_NOTE,
    "Fw": SCHEDULE_NOTE,
    "pressure": SCHEDULE_NOTE,
    "Foil": SCHEDULE_NOTE,
    "Fremoved": SCHEDULE_NOTE,
    "Fpaa": "set by the Raman controller in APC batches: run the comparison with and without it",
}

DECLINE_G_L = 2.0  # peak minus final titer above this counts as a late-batch decline (as in the proposal)
STARTUP_H = 50     # substrate is high at the start of every batch; ignore that phase
S_ONSET_G_L = 0.1  # substrate above this after start-up counts as accumulating...
SUSTAINED_H = 10   # ...if it stays there this long (or to the end); brief spikes near 90 h don't count


def load():
    path = DATA_DIR / "process_variables.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run explore_data.py first.")
    df = pd.read_csv(path).drop(columns="raman_recorded")
    df["Batch_ID"] = df["Batch_ID"].astype(int)
    df = df[df["Batch_ID"] <= 90].sort_values(["Batch_ID", "Time"], ignore_index=True)
    group_of = {b: name for name, ids in GROUPS.items() for b in ids}
    df["group"] = df["Batch_ID"].map(group_of)
    names = pd.read_csv(DATA_DIR / "column_names.csv")
    return df, names


def rows_per_batch(df):
    section("1. ROWS (batches 1-90)")
    rows = df.groupby("Batch_ID").size()
    print(f"Total rows: {len(df):,} across {rows.size} batches")
    print(f"Rows per batch: min {rows.min()}, median {rows.median():.0f}, max {rows.max()}")
    by_group = rows.groupby(df.groupby("Batch_ID")["group"].first()).agg(["sum", "min", "median", "max"])
    print(by_group.loc[list(GROUPS)].to_string())


def sampling(df):
    section("2. SAMPLING OF P vs P_offline")
    dt = df.groupby("Batch_ID")["Time"].diff().round(4).value_counts()
    print(f"Row interval (h): {dt.to_dict()}")
    print(f"P non-null: {df['P'].notna().sum():,} of {len(df):,} rows (every row)")

    off = df.dropna(subset=["P_offline"])
    n_off = off.groupby("Batch_ID").size()
    off_dt = off.groupby("Batch_ID")["Time"].diff().round(2).value_counts()
    first, last = off.groupby("Batch_ID")["Time"].min(), off.groupby("Batch_ID")["Time"].max()
    print(f"P_offline non-null: {len(off):,} rows ({len(off) / len(df):.1%})")
    print(f"P_offline values per batch: min {n_off.min()}, median {n_off.median():.0f}, max {n_off.max()}")
    print(f"Interval between P_offline samples (h) -> count: {off_dt.to_dict()}")
    print(f"First sample at {first.min():g}-{first.max():g} h; last sample at {last.min():g}-{last.max():g} h")

    same_rows = df[OFFLINE].notna().eq(df["P_offline"].notna(), axis=0).all()
    print(f"Other offline columns sampled on exactly the same rows: {same_rows.to_dict()}")

    # Is P_offline a noisy and/or delayed copy of P, or the same value?
    diff = off["P_offline"] - off["P"]
    print(f"P_offline - P at the same row: max |diff| {diff.abs().max():.3g} g/L, "
          f"rows identical: {(diff == 0).mean():.1%}")
    lag_err = {lag: (off["P_offline"] - df.groupby("Batch_ID")["P"].shift(lag).loc[off.index]).abs().mean()
               for lag in range(0, 61)}
    best = min(lag_err, key=lag_err.get)
    print(f"Mean |P_offline - P shifted by k rows| is smallest at k = {best} ({best * 0.2:g} h): "
          f"{lag_err[best]:.3g} g/L (k = 0: {lag_err[0]:.3g} g/L)")
    return n_off


def column_categories(df, names):
    section("3. COLUMNS BY CATEGORY")
    full = names.set_index("short_name")["full_name"]
    raman = [n for n in names["short_name"] if n.isdigit()]
    constant = [c for c in df.columns if c != "group" and df[c].nunique() <= 1]
    used = set(METADATA + TARGETS + OFFLINE + ["group"])
    online = [c for c in df.columns if c not in used]

    def show(title, cols, notes=None):
        print(f"\n{title} ({len(cols)}):")
        for c in cols:
            note = (notes or {}).get(c, "")
            print(f"  {c:<18} {full[c]:<62} {note}")

    notes = dict(RULE_NOTES)
    notes.update({c: "constant in batches 1-90, no information" for c in constant if c in online})
    show("Online process variables (input candidates)", online, notes)
    show("Target candidates", TARGETS)
    show("Offline lab measurements (never inputs: a soft sensor does not have them)", OFFLINE)
    show("Metadata / labels (never inputs)", METADATA)
    print(f"\nRaman spectra (out of scope): {len(raman)} columns named {raman[0]} ... {raman[-1]}")
    return online, constant


def schedule_share(sub, col):
    """Share of time points at which every batch still running has the same value of col
    (time points with fewer than half the batches still running are skipped)."""
    t = sub["Time"].round(1)
    n_unique = sub.groupby(t)[col].nunique()
    running = sub.groupby(t).size()
    return (n_unique[running >= 0.5 * sub["Batch_ID"].nunique()] == 1).mean()


def assumption_checks(df, online, constant):
    section("4. CHECKS OF THE FEATURE-SET ASSUMPTIONS")

    print("Labels:")
    labels = df.groupby("group")[["Control_ref", "PAT_ref", "Fault_ref", "Fault_flag"]].agg(lambda s: sorted(s.unique()))
    print(labels.loc[list(GROUPS)].to_string())
    print(f"\nConstant columns in batches 1-90: {constant}")

    print("\nShare of time points where an input has the SAME value in every running batch")
    print("(1.0 = a fixed schedule, so the variable only encodes time):")
    shares = pd.DataFrame({name: {c: schedule_share(df[df["group"] == name], c) for c in online}
                           for name in GROUPS})
    shares.insert(0, "all 1-90", [schedule_share(df, c) for c in online])
    print(shares.sort_values("all 1-90", ascending=False).round(2).to_string())

    slope, intercept = np.polyfit(df["V"], df["Wt"], 1)
    resid = df["Wt"] - (slope * df["V"] + intercept)
    print(f"\nWt vs V: correlation {df['V'].corr(df['Wt']):.4f}; Wt = {slope:.4f} * V + {intercept:,.0f}, "
          f"residual SD {resid.std():,.0f} kg (Wt SD {df['Wt'].std():,.0f} kg)")

    print("\nCorrelation among variables expected to be collinear:")
    print(df[COLLINEAR].corr().round(2).to_string())

    # VIF of input j = j-th diagonal element of the inverse of the inputs' correlation matrix
    sets = {"14 inputs": FEATURES, "15 inputs (with Fpaa)": FEATURES + ["Fpaa"]}
    vif = pd.DataFrame({name: pd.Series(np.diag(np.linalg.inv(df[cols].corr().to_numpy())), index=cols)
                        for name, cols in sets.items()})
    print("\nVariance inflation factors of the model inputs:")
    print(vif.sort_values("15 inputs (with Fpaa)", ascending=False).round(1).to_string())
    print(f"r(CER, CO2outgas) = {df['CER'].corr(df['CO2outgas']):.2f}, r(O2, OUR) = {df['O2'].corr(df['OUR']):.2f}")


def titer_and_substrate(df):
    section("5. TITER DECLINE, SUBSTRATE ACCUMULATION, FINAL-TITER VARIANCE")
    g = df.groupby("Batch_ID")
    b = pd.DataFrame({
        "group": g["group"].first(),
        "end_time": g["Time"].max(),
        "peak_P": g["P"].max(),
        "peak_time": df.loc[g["P"].idxmax()].set_index("Batch_ID")["Time"],
        "final_P": g["P"].last(),
    })
    b["decline"] = b["peak_P"] - b["final_P"]
    b["declines"] = b["decline"] > DECLINE_G_L
    # Minimum of S over the next SUSTAINED_H hours of the same batch (fewer rows near the end)
    window = round(SUSTAINED_H / 0.2)
    s_ahead_min = df.groupby("Batch_ID")["S"].transform(
        lambda s: s[::-1].rolling(window, min_periods=1).min()[::-1])
    late = df[(df["Time"] > STARTUP_H) & (s_ahead_min > S_ONSET_G_L)]
    b["S_onset_time"] = late.groupby("Batch_ID")["Time"].min()
    b["S_accumulates"] = b["S_onset_time"].notna()
    b["S_onset_minus_peak_h"] = b["S_onset_time"] - b["peak_time"]

    print(f"Decline = peak P - final P > {DECLINE_G_L} g/L. Substrate accumulation = S > {S_ONSET_G_L} g/L "
          f"after {STARTUP_H} h, sustained for {SUSTAINED_H} h or until the batch ends.")
    summary = b.groupby("group").agg(
        batches=("declines", "size"),
        declining=("declines", "sum"),
        S_accumulates=("S_accumulates", "sum"),
    ).loc[list(GROUPS)]
    peak = b[b["declines"]].groupby("group")["peak_time"].agg(["min", "median", "max"])
    summary = summary.join(peak.add_prefix("peak_time_h_declining_"))
    print(summary.to_string())

    print("\nDeclining vs substrate accumulation (batch counts):")
    print(pd.crosstab(b["declines"], b["S_accumulates"]).to_string())
    both = b[b["declines"] & b["S_accumulates"]]
    if len(both):
        lag = both["S_onset_minus_peak_h"]
        print(f"For batches with both: S onset minus titer peak (h): median {lag.median():g}, "
              f"range {lag.min():g} to {lag.max():g}")

    print("\nFinal titer by group (g/L):")
    final = b.groupby("group")["final_P"]
    print(final.agg(["mean", "std", "min", "max"]).loc[list(GROUPS)].round(2).to_string())
    samples = [final.get_group(name) for name in GROUPS]
    bf = stats.levene(*samples, center="median")
    print(f"Brown-Forsythe test, 3 groups: W = {bf.statistic:.2f}, p = {bf.pvalue:.2g}")

    b.to_csv(DATA_DIR / "batch_checks.csv")
    print(f"\nPer-batch table saved to {(DATA_DIR / 'batch_checks.csv').relative_to(HERE)}")


def main():
    df, names = load()
    rows_per_batch(df)
    sampling(df)
    online, constant = column_categories(df, names)
    assumption_checks(df, online, constant)
    titer_and_substrate(df)


if __name__ == "__main__":
    main()
