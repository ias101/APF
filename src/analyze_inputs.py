"""Which inputs matter to the tuned LightGBM models? For interpretation only, not for model selection.

1. Share of total split gain per group of inputs (models trained at the test origin on d_1..d_1941).
2. Ablation on the five validation folds: retrain without one group and score the average of the
   direct and recursive models.
Output: outputs/tables/lgbm_importance.csv, lgbm_ablation.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import CV_FOLDS, TAB_DIR, TEST_ORIGIN, Scorer, load_data
from models_lgbm import Known, fit_predict, tuned_settings

GROUPS = {
    "recent sales": [f"lag{k}" for k in range(7)] + [f"mean{w}" for w in (7, 14, 28, 56, 182, 365)] + ["std28"]
                    + [f"same_wd{k}" for k in range(1, 5)] + ["same_wd_mean4", "same_wd_mean8"],
    "share of zeros / last sale": ["zero_share28", "zero_share182", "days_since_sale"],
    "product identity and age": ["item", "age"],
    "calendar": ["wday", "month", "mday", "doy", "year"],
    "SNAP": ["snap"],
    "events": ["event1", "type1", "event2", "event_next", "event_prev"],
    "price": ["price", "price_vs_mean", "price_vs_max", "price_vs_8w", "price_change_1w"],
    "horizon": ["h"],
}
ABLATIONS = {
    "all inputs": [],
    "without calendar": GROUPS["calendar"],
    "without SNAP": GROUPS["SNAP"],
    "without events": GROUPS["events"],
    "without price": GROUPS["price"],
    "without calendar, SNAP, events and price": GROUPS["calendar"] + GROUPS["SNAP"] + GROUPS["events"] + GROUPS["price"],
}
MODES = ("direct", "recursive")
JOBS = 16


def importance(data, known) -> pd.DataFrame:
    out = {}
    for mode in MODES:
        _, booster = fit_predict(data, TEST_ORIGIN, mode, n_jobs=JOBS, known=known, return_model=True,
                                 **tuned_settings(mode))
        gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name(), dtype=float)
        assert set(gain.index) <= {f for fs in GROUPS.values() for f in fs}, "ungrouped input"
        out[mode] = pd.Series({g: gain.reindex(fs).sum() for g, fs in GROUPS.items()}) / gain.sum()
    return pd.DataFrame(out).sort_values("direct", ascending=False)


def ablation(data, known) -> pd.DataFrame:
    rows = []
    for fold, T in CV_FOLDS.items():
        scorer = Scorer(data, T)
        for name, drop in ABLATIONS.items():
            f = np.mean([fit_predict(data, T, mode, n_jobs=JOBS, known=known, drop=tuple(drop),
                                     **tuned_settings(mode)) for mode in MODES], axis=0)
            rows.append({"fold": fold, "inputs": name, **scorer.score(f)})
        print(f"{fold} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    data = load_data()
    known = Known(data)
    imp = importance(data, known)
    imp.to_csv(TAB_DIR / "lgbm_importance.csv")
    print(imp.round(3).to_string())
    abl = ablation(data, known)
    abl.to_csv(TAB_DIR / "lgbm_ablation.csv", index=False)
    mean = abl.groupby("inputs")[["wrmsse_2level", "wrmsse_item", "rmsse_total"]].mean().reindex(ABLATIONS)
    mean["change_pct"] = 100 * (mean.wrmsse_2level / mean.wrmsse_2level.iloc[0] - 1)
    print(mean.round(4).to_string())


if __name__ == "__main__":
    main()
