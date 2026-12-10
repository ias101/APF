# 28-day sales forecasting: Walmart TX_3, department FOODS_3

Final project for *Applied Forecasting in Complex Systems* (UvA). Daily unit sales of 823 products,
forecast 28 days ahead.

## Result

Score = ½ revenue-weighted product WRMSSE + ½ RMSSE of the department total (lower is better).

| | Validation (5 folds) | Test (23 May – 19 June 2016) |
|---|---|---|
| Benchmark: mean of the last four same weekdays | 0.913 | 0.904 |
| **Selected: average of two LightGBM models and a neural net** | **0.795** (−13%) | **0.830** (−8%) |

- The selected model beats the benchmark in 5 of 5 folds; on the three folds never used for tuning the gain is 14%.
- Test window: product level 0.953 vs 1.063, total 0.708 vs 0.745, total bias +0.5%.
- On the test window the direct LightGBM alone scored 0.813 and the neural net alone 0.919. The choice was
  fixed before the test and was not changed.
- Input removal (LightGBM average, validation, 0.800 with all inputs): without calendar +7.9%, SNAP +1.7%,
  events +1.3%, price +0.1%; without all four +15% (0.920, no better than the benchmark).

## Method

- **Validation:** rolling origin, five 28-day windows (one in 2015, four consecutive in 2016). Rule fixed in
  advance: replace the benchmark only if the mean score is lower and at least 4 of 5 folds are won.
- **Candidates:** naive family, ETS, ARIMA, Theta, Croston-type methods (per product); global LightGBM
  (direct and recursive) and a small neural net (all products together); equal-weight averages; a top-down
  reconciliation variant.
- **Inputs of the global models:** lags and rolling statistics up to the forecast origin, calendar, SNAP,
  events, price, product identity.
- **Tuning:** folds 3 and 4 only (`src/tune_lgbm.py`, `src/tune_nn.py`, choice rule in `src/summarize_tuning.py`).
  The best number of boosting rounds was first found at the edge of the grid, so the grid was extended.

## Files

```
src/            models, scoring, figures (common.py holds folds and metrics)
jobs/           Slurm scripts and task lists used on SURF Snellius
outputs/        forecasts, tables, figures, submission files
presentation/   speaker script and Q&A preparation
```

Submission files: `outputs/submission/forecast_evaluation_d1942_d1969.csv` (test window) and
`forecast_validation_d1914_d1941.csv`.

## Reproduce

The data files go in the project root. Python 3.13, `pip install -r requirements.txt`.

Run in this order. Each line of a `jobs/*.tasks` file is one command, to be run as `python <line>`.

```
python src/eda.py
python src/run_cv.py baseline stats total --folds F1,F2,F3,F4,F5,TEST
#   tuning: all lines of jobs/tune-lgbm.tasks, jobs/tune-lgbm-low.tasks and jobs/tune-nn.tasks
python src/summarize_tuning.py                      # applies the choice rule, writes tuning_choice.json
python src/run_cv.py lgbm nn --folds F1,F2,F3,F4,F5,TEST
python src/evaluate.py                              # selects the model (validation folds only)
python src/run_final.py                             # scores the test window, writes the submission files
python src/analyze_inputs.py                        # feature importance and ablation
python src/figures.py timeline cv test
```

On Snellius the task files run as job arrays. Submit from the project root, with `logs/` present:

```
sbatch jobs/setup-venv.sbatch                       # creates .venv (CPU build of torch)
sbatch --array=1-6 jobs/array.sbatch jobs/cv-lgbm.tasks
```

The heavy steps were run on SURF Snellius (AMD Rome CPU nodes): statistics, tuning, LightGBM, neural net and
input analysis. Scoring, selection and figures were run locally.

## Things to know

- **Evaluation file.** `sales_test_evaluation_afcs_2026.csv` is read only by `load_eval()`, used after the model
  was selected. It was not copied to the cluster.
- **Metric.** The first plan scored the product level only. It was changed to the two-level score after the
  simple benchmarks and a few early trial runs had been seen, because product-only scoring favours a flat
  line (28-day mean) that is poor on the department total.
- **Reproducibility.** Results agreed exactly between the local machine and Snellius for all simple and
  exponential-smoothing models. Automatic ARIMA differed slightly (0.6% on average); the total-level
  regression with ARIMA errors differed more (up to 9% in one fold). All reported numbers come from Snellius.
