# Real-time soft sensor for penicillin titer: ridge regression vs. LightGBM

IE 7280 Statistical Methods in Engineering, final project (Northeastern, Fall 2026). Tejas Khadke.

In industrial penicillin production, titer is measured by an off-line lab assay every 12 h,
with results about 4 h late, while process variables are logged every 12 minutes. This
project builds a soft sensor that predicts titer in real time from on-line measurements
only, and compares a ridge regression baseline with gradient-boosted trees (LightGBM) on the
IndPenSim benchmark (Goldrick et al., 2015; 2019). Models are always tested on batches they
have never seen.

## Main result

Test set: 18 held-out batches (6 recipe-driven, 6 operator-controlled, 6 Raman-based APC),
20,800 samples. Inputs: 14 on-line variables, without Fpaa (with Fpaa every metric moves by
less than 0.1 g/L).

| Model | RMSE (g/L) | MAE (g/L) | R² |
|---|---|---|---|
| Ridge | 3.295 | 2.475 | 0.903 |
| LightGBM | 1.804 | 1.122 | 0.971 |

LightGBM has the lower per-batch RMSE in 17 of 18 test batches, and batch 21 is a tie
(2.868 vs 2.871 g/L). Paired Wilcoxon signed-rank test on per-batch RMSE: W = 0,
p = 7.6 × 10⁻⁶.

## Secondary experiment: an unseen control strategy

Train on the recipe and operator batches (1–60) and test on all 30 APC batches (61–90),
whose control strategy is absent from training. Without Fpaa:

| Model | RMSE (g/L) | MAE (g/L) | R² |
|---|---|---|---|
| Ridge | 2.708 | 2.100 | 0.931 |
| LightGBM | 1.468 | 0.978 | 0.980 |

LightGBM has the lower per-batch RMSE in 26 of 30 batches (W = 17, p = 3.9 × 10⁻⁷). Errors
are lower than in the main experiment because APC batches never show the late titer decline,
where most of the error occurs. On the 6 APC batches that are also in the main test set,
leaving APC out of training raised ridge's median per-batch RMSE from 2.56 to 2.81 g/L,
while LightGBM's did not rise (0.99 to 0.70 g/L).

## Reproducing every number and figure

### 1. Get the data

Download the IndPenSim 100-batch dataset from https://doi.org/10.17632/pdnjz7zz5x.1 and save
the CSV (about 2.5 GB: 100 batches, 37 process columns and 2,200 Raman columns) as
`data.csv` in this folder. It is not in the repository because it exceeds GitHub's 100 MB
file limit. Its header has a known defect (one column name contains unquoted commas), which
`explore_data.py` repairs.

### 2. Install

Python 3.14 with the package versions in `requirements.txt`:

```
pip install -r requirements.txt
```

### 3. Run everything

One command runs every step below in order and stops at the first error:

```
python run_all.py                 # everything, about 35 minutes
python run_all.py --skip-tuning   # about 2 minutes
```

`--skip-tuning` skips the four grid searches (steps 5, 6, 9 and 10) and evaluates with the
tuned settings already saved in `results/*_cv.csv`; the test numbers and figures come out the
same. If `data.csv` is elsewhere, add `--data path/to/data.csv`.

To run the steps one at a time instead, from this folder (times are for a 12-core Windows PC):

| Step | Command | Time | Writes |
|---|---|---|---|
| 1 | `python explore_data.py` | ~1 min | `eda_output/`: process variables with short names, summaries |
| 2 | `python make_plots.py` | seconds | `eda_output/figures/`: EDA figures |
| 3 | `python check_data.py` | seconds | Prints the data checks, titer decline vs substrate accumulation, and the Brown–Forsythe test; `eda_output/batch_checks.csv` |
| 4 | `python split_batches.py` | seconds | `batch_split.csv`: train/test splits and CV folds |
| 5 | `python train_ridge.py` | seconds | `results/ridge_cv.csv`, `results/ridge_coefficients.csv` |
| 6 | `python train_lgbm.py` | ~16 min | `results/lgbm_cv.csv`, `results/lgbm_importance.csv` |
| 7 | `python evaluate.py` | ~30 s | `results/test_metrics.csv`, `test_per_batch.csv`, `test_predictions.csv` |
| 8 | `python plot_results.py` | seconds | `results/figures/` |
| 9 | `python train_ridge.py --split secondary` | seconds | `results/secondary/` |
| 10 | `python train_lgbm.py --split secondary` | ~16 min | `results/secondary/` |
| 11 | `python evaluate.py --split secondary` | ~30 s | `results/secondary/` (needs step 7 first) |

`batch_split.csv` and everything in `results/` are committed, so the outputs can be checked
without re-running. Re-running reproduces them exactly: the split uses a fixed seed and
LightGBM runs in deterministic mode.

### Where the reported numbers come from

| Number | Source |
|---|---|
| Test RMSE, MAE, R², per-batch RMSE, Wilcoxon test, error before and after the titer peak | `evaluate.py` output; `results/test_*.csv` |
| Tuned settings and CV RMSE | `train_ridge.py`, `train_lgbm.py` output; `results/*_cv.csv` |
| Test batches and fold composition | `split_batches.py` output; `batch_split.csv` |
| Collinearity of the inputs (VIF, correlations) | `check_data.py` output, section 4 |
| Titer decline vs substrate accumulation, final-titer variance (Brown–Forsythe) | `check_data.py` output, section 5 |
| Parity plot, per-batch RMSE chart, titer trajectories | `plot_results.py`; `results/figures/` |
| Secondary experiment, including the comparison on the 6 shared APC batches | `evaluate.py --split secondary` output; `results/secondary/` |

## Design choices

- **Split by batch, never by row.** Rows within a batch are autocorrelated, so a row split
  leaks information. 18 test batches, 6 per control strategy, drawn once with seed 42 and
  held out until the final evaluation (`split_batches.py`).
- **Tuning by stratified grouped CV** on training batches only: `StratifiedGroupKFold`,
  4 folds, each batch in one fold. Each validation fold is 18 batches, 6 per strategy, the
  same size and mix as the test set. Both models use the same folds.
- **Inputs: 14 on-line variables** (time; sugar, acid, base, cooling- and heating-water
  flows; dissolved O₂; vessel weight; pH; temperature; off-gas CO₂ and O₂; OUR; CER).
  Excluded:
  - off-line lab columns: a real soft sensor does not have them, and one is the target
  - substrate, volume and generated heat: the plant does not measure them
  - set-points on the same schedule in every batch: they only encode time
  - Raman spectra: out of scope
- **Fpaa (PAA flow) is run with and without.** In APC batches a Raman-based controller sets
  it, so it may carry information about the target.
- **Scaling is fit inside each training fold** (scikit-learn pipeline), never on
  validation or test batches.
- **The test set was scored once,** after tuning was final.
- **Target: the simulator's dense titer `P`.** A real soft sensor would be trained on the
  sparse 12-hourly assays; using the dense value isolates the model comparison and is a
  stated limitation.

## References

Goldrick, S., Ştefan, A., Lovett, D., Montague, G., Lennox, B. (2015). The development of an
industrial-scale fed-batch fermentation simulation. *Journal of Biotechnology* 193, 70–82.

Goldrick, S., Duran-Villalobos, C.A., Jankauskas, K., Lovett, D., Farid, S.S., Lennox, B.
(2019). Modern day monitoring and control challenges outlined on an industrial-scale
benchmark fermentation process. *Computers & Chemical Engineering* 130, 106471.
