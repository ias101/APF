"""Scores all saved forecasts, builds ensembles / reconciled variants and applies the selection rule.

Primary score: WRMSSE averaged over the two levels of this subset (M5 style): the
revenue-weighted product level and the department total. Both are also reported.

Selection rule (fixed before comparing the candidates):
  1. mean score over the 5 folds is lower than the benchmark's,
  2. the candidate wins at least 4 of the 5 folds.
Among the candidates that pass, the lowest mean score is selected.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import CV_FOLDS, FC_DIR, H, TAB_DIR, Scorer, load_data, load_fc, origin_of, save_fc
from models_total import reconcile_top_down

BENCHMARK = "SWA4"
PRIMARY = "wrmsse_2level"
UNTUNED_FOLDS = ["F1", "F2", "F5"]   # F3 and F4 were used to tune the machine-learning models
GROUPS = {
    "Benchmark": ["Naive", "SNaive7", "MA28", "SWA4", "SWA8"],
    "Statistical": ["SES", "SeasonalES", "ETS", "Theta", "ARIMA", "CrostonSBA", "TSB", "IMAPA", "ADIDA"],
    "Machine learning": ["LGBM_direct", "LGBM_recursive", "NeuralNet"],
    "Ensemble": ["Ens_LGBM", "Ens_ML", "Ens_ML_ETS"],
    "Ensemble + reconciliation": ["Ens_ML_rec"],
}
ENSEMBLES = {
    "Ens_LGBM": ["LGBM_direct", "LGBM_recursive"],
    "Ens_ML": ["LGBM_direct", "LGBM_recursive", "NeuralNet"],
    "Ens_ML_ETS": ["LGBM_direct", "LGBM_recursive", "NeuralNet", "ETS"],
}
ALL_MODELS = [m for ms in GROUPS.values() for m in ms]


def build_combinations(fold: str) -> None:
    """Equal-weight ensembles, and Ens_ML rescaled to the mean of its own and the DynReg total."""
    for name, members in ENSEMBLES.items():
        if all((FC_DIR / fold / f"{m}.npy").exists() for m in members):
            save_fc(fold, name, np.mean([load_fc(fold, m) for m in members], axis=0))
    if (FC_DIR / fold / "Ens_ML.npy").exists() and (FC_DIR / fold / "TotalDynReg.npy").exists():
        ens = load_fc(fold, "Ens_ML")
        target = 0.5 * (ens.sum(axis=0) + load_fc(fold, "TotalDynReg")[0])
        save_fc(fold, "Ens_ML_rec", reconcile_top_down(ens, target))


def score_folds(data, folds: list[str], actuals: dict | None = None) -> pd.DataFrame:
    rows = []
    for fold in folds:
        build_combinations(fold)
        scorer = Scorer(data, origin_of(fold), None if actuals is None else actuals[fold])
        for group, models in GROUPS.items():
            for m in models:
                if (FC_DIR / fold / f"{m}.npy").exists():
                    rows.append({"fold": fold, "group": group, "model": m, **scorer.score(load_fc(fold, m))})
    return pd.DataFrame(rows)


def selection_table(scores: pd.DataFrame) -> pd.DataFrame:
    wide = scores.pivot(index="model", columns="fold", values=PRIMARY)
    mean = scores.groupby("model")[["wrmsse_2level", "wrmsse_item", "rmsse_total", "mean_rmsse", "mae", "bias_pct"]].mean()
    mean["fold_wins"] = (wide.lt(wide.loc[BENCHMARK], axis=1)).sum(axis=1)
    if set(UNTUNED_FOLDS) <= set(wide.columns):
        mean["untuned_folds_mean"] = wide[UNTUNED_FOLDS].mean(axis=1)
    mean["vs_benchmark_pct"] = 100 * (mean[PRIMARY] / mean[PRIMARY][BENCHMARK] - 1)
    mean["passes_rule"] = (mean[PRIMARY] < mean[PRIMARY][BENCHMARK]) & (mean.fold_wins >= 4)
    group = scores.drop_duplicates("model").set_index("model").group
    mean.insert(0, "group", group)
    return mean.sort_values(PRIMARY)


def breakdowns(data, folds: list[str], models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    classes = pd.read_csv(TAB_DIR / "item_classes.csv")["class"].to_numpy()
    by_week, by_class = [], []
    for fold in folds:
        s = Scorer(data, origin_of(fold))
        for m in models:
            f = load_fc(fold, m).astype(float)
            for w in range(4):
                days = slice(7 * w, 7 * w + 7)
                r = np.sqrt(np.mean((s.actual[:, days] - f[:, days]) ** 2, axis=1) / s.scale)
                by_week.append({"fold": fold, "model": m, "week": w + 1, "wrmsse_item": np.nansum(s.w * r)})
            r = s.item_rmsse(f)
            for c in ("smooth", "erratic", "intermittent", "lumpy"):
                sel = (classes == c) & ~np.isnan(r)
                by_class.append({"fold": fold, "model": m, "class": c, "mean_rmsse": r[sel].mean(), "n": sel.sum()})
    return (pd.DataFrame(by_week).groupby(["model", "week"]).wrmsse_item.mean().unstack(),
            pd.DataFrame(by_class).groupby(["model", "class"]).mean_rmsse.mean().unstack())


def bootstrap_gain(data, folds: list[str], candidate: str, benchmark: str = BENCHMARK,
                   n_boot: int = 4000, seed: int = 0) -> dict:
    """Paired bootstrap over items of the change in item-level WRMSSE (candidate - benchmark)."""
    num_c, num_b, weight = [], [], []
    for fold in folds:
        s = Scorer(data, origin_of(fold))
        num_c.append(np.nan_to_num(s.item_rmsse(load_fc(fold, candidate))))
        num_b.append(np.nan_to_num(s.item_rmsse(load_fc(fold, benchmark))))
        weight.append(s.w)
    c, b, w = np.array(num_c), np.array(num_b), np.array(weight)
    rng = np.random.default_rng(seed)
    n = data.n_items
    gains = []
    for _ in range(n_boot):
        k = rng.integers(0, n, n)
        wk = w[:, k] / w[:, k].sum(axis=1, keepdims=True)
        gains.append(np.mean((wk * (c[:, k] - b[:, k])).sum(axis=1)))
    share_better = float(np.mean(c.mean(axis=0) < b.mean(axis=0)))
    return {"diff": float(np.mean((w * (c - b)).sum(axis=1))),
            "ci95": [float(np.quantile(gains, q)) for q in (0.025, 0.975)],
            "share_items_better": share_better}


def main() -> None:
    data = load_data()
    folds = list(CV_FOLDS)
    scores = score_folds(data, folds)
    scores.to_csv(TAB_DIR / "cv_scores_by_fold.csv", index=False)
    table = selection_table(scores)
    table.to_csv(TAB_DIR / "cv_summary.csv")
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())
    print("\nprimary score by fold")
    print(scores.pivot(index="model", columns="fold", values=PRIMARY).loc[table.index].round(4).to_string())
    print("\nproduct-level WRMSSE by fold")
    print(scores.pivot(index="model", columns="fold", values="wrmsse_item").loc[table.index].round(4).to_string())
    print("\ntotal-level RMSSE by fold")
    print(scores.pivot(index="model", columns="fold", values="rmsse_total").loc[table.index].round(4).to_string())

    passing = table[table.passes_rule]
    selected = passing.index[0] if len(passing) else BENCHMARK
    shown = [m for m in [BENCHMARK, "ARIMA", "LGBM_direct", "LGBM_recursive", "NeuralNet", selected]
             if m in table.index]
    shown = list(dict.fromkeys(shown))
    week, cls = breakdowns(data, folds, shown)
    week.to_csv(TAB_DIR / "cv_by_week.csv")
    cls.to_csv(TAB_DIR / "cv_by_class.csv")
    boot = bootstrap_gain(data, folds, selected)
    info = {"benchmark": BENCHMARK, "selected": selected, "bootstrap_vs_benchmark": boot}
    (TAB_DIR / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("\nby forecast week\n", week.round(4), "\n\nby demand class (mean RMSSE)\n", cls.round(4))
    print("\nselected:", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
