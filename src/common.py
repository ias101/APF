"""Shared data loading, fold definitions and metrics for the AFCS final project.

Convention: arrays are (n_items, n_days). A forecast origin T means "the first T days
(d_1..d_T) are known"; the forecast covers d_{T+1}..d_{T+28}.

The evaluation file (d_1942..d_1969) is NOT part of `load_data()`. It is only read by
`load_eval()`, which is called by the final scoring script after all choices are made.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"
TAB_DIR = OUT / "tables"
FC_DIR = OUT / "forecasts"
for _p in (FIG_DIR, TAB_DIR, FC_DIR):
    _p.mkdir(parents=True, exist_ok=True)

H = 28  # forecast horizon in days

# Rolling-origin validation folds: name -> origin T (number of known days).
# All windows start on a Monday. F1 is the same season one year before the test window.
CV_FOLDS = {
    "F1": 1577,  # 2015-05-25 .. 2015-06-21 (same season, previous year)
    "F2": 1829,  # 2016-02-01 .. 2016-02-28
    "F3": 1857,  # 2016-02-29 .. 2016-03-27
    "F4": 1885,  # 2016-03-28 .. 2016-04-24
    "F5": 1913,  # 2016-04-25 .. 2016-05-22 (course validation file)
}
TEST_ORIGIN = 1941  # 2016-05-23 .. 2016-06-19 (course evaluation file, one-shot)


@dataclass
class Data:
    items: list[str]        # item ids, e.g. FOODS_3_001
    ids: list[str]          # submission ids, e.g. FOODS_3_001_TX_3_validation
    Y: np.ndarray           # unit sales, NaN for d > 1941
    cal: pd.DataFrame       # calendar, one row per day (1969 rows)
    P: np.ndarray           # daily sell price (weekly price repeated), NaN before release
    release: np.ndarray     # first day index (0-based) with a price, per item

    @property
    def n_items(self) -> int:
        return len(self.items)


def load_calendar() -> pd.DataFrame:
    cal = pd.read_csv(ROOT / "calendar_afcs2026.csv")
    cal["date"] = pd.to_datetime(cal["date"], format="%m/%d/%Y")
    cal["d"] = np.arange(1, len(cal) + 1)
    return cal


def load_data() -> Data:
    cal = load_calendar()
    train = pd.read_csv(ROOT / "sales_train_validation_afcs2026.csv")
    valid = pd.read_csv(ROOT / "sales_test_validation_afcs2025.csv")
    assert (train["id"].values == valid["id"].values).all()
    ids = train["id"].tolist()
    items = [i.replace("_TX_3_validation", "") for i in ids]
    known = np.concatenate(
        [train.drop(columns="id").values, valid.drop(columns="id").values], axis=1
    )
    Y = np.full((len(ids), len(cal)), np.nan, dtype=np.float32)
    Y[:, : known.shape[1]] = known

    prices = pd.read_csv(ROOT / "sell_prices_afcs2026.csv")
    wide = prices.pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
    wide = wide.reindex(index=items)
    P = wide.reindex(columns=cal["wm_yr_wk"].values).values.astype(np.float32)
    release = np.argmax(~np.isnan(P), axis=1)
    return Data(items=items, ids=ids, Y=Y, cal=cal, P=P, release=release)


def load_eval(data: Data) -> np.ndarray:
    """Evaluation actuals (d_1942..d_1969). Use only for the final one-shot test."""
    ev = pd.read_csv(ROOT / "sales_test_evaluation_afcs_2026.csv")
    assert (ev["id"].values == np.array(data.ids)).all()
    return ev.drop(columns="id").values.astype(np.float32)


# --------------------------------------------------------------------------- metrics
def rmsse_scale(history: np.ndarray) -> np.ndarray:
    """Mean squared one-step naive error, counted from each series' first sale (M5)."""
    hist = np.atleast_2d(history).astype(np.float64)
    scale = np.full(hist.shape[0], np.nan)
    for i, y in enumerate(hist):
        nz = np.flatnonzero(y > 0)
        if len(nz) and len(y) - nz[0] > 1:
            v = np.mean(np.diff(y[nz[0]:]) ** 2)
            if v > 0:
                scale[i] = v
    return scale


def revenue_weights(data: Data, T: int) -> np.ndarray:
    """Dollar-sales share of each item over the last 28 known days (M5 weighting)."""
    rev = np.nansum(data.Y[:, T - H:T] * data.P[:, T - H:T], axis=1)
    return rev / rev.sum()


class Scorer:
    """Pre-computes scales/weights for one origin and scores (n_items, 28) forecasts."""

    def __init__(self, data: Data, T: int, actual: np.ndarray | None = None):
        self.T = T
        self.actual = (data.Y[:, T:T + H] if actual is None else actual).astype(np.float64)
        assert self.actual.shape == (data.n_items, H) and not np.isnan(self.actual).any()
        hist = np.nan_to_num(data.Y[:, :T])
        self.scale = rmsse_scale(hist)
        self.scale_total = rmsse_scale(hist.sum(axis=0))[0]
        w = revenue_weights(data, T)
        w = np.where(np.isnan(self.scale), 0.0, w)
        self.w = w / w.sum()

    def item_rmsse(self, f: np.ndarray) -> np.ndarray:
        mse = np.mean((self.actual - f) ** 2, axis=1)
        return np.sqrt(mse / self.scale)

    def score(self, f: np.ndarray) -> dict:
        f = np.clip(np.asarray(f, dtype=np.float64), 0, None)
        r = self.item_rmsse(f)
        wr = float(np.nansum(self.w * r))
        tot_a, tot_f = self.actual.sum(axis=0), f.sum(axis=0)
        rt = float(np.sqrt(np.mean((tot_a - tot_f) ** 2) / self.scale_total))
        return {
            "wrmsse_item": wr,                      # primary metric
            "rmsse_total": rt,                      # store-department total
            "wrmsse_2level": 0.5 * (wr + rt),
            "mean_rmsse": float(np.nanmean(r)),     # all items weighted equally
            "mae": float(np.mean(np.abs(self.actual - f))),
            "rmse": float(np.sqrt(np.mean((self.actual - f) ** 2))),
            "bias_pct": float(100 * (tot_f.sum() - tot_a.sum()) / tot_a.sum()),
        }


# ----------------------------------------------------------------------- forecast I/O
def save_fc(fold: str, model: str, f: np.ndarray) -> None:
    d = FC_DIR / fold
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{model}.npy", np.clip(f, 0, None).astype(np.float32))


def load_fc(fold: str, model: str) -> np.ndarray:
    return np.load(FC_DIR / fold / f"{model}.npy")


def origin_of(fold: str) -> int:
    return TEST_ORIGIN if fold == "TEST" else CV_FOLDS[fold]
