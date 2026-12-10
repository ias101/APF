"""Global LightGBM models: one model for all 823 items.

A training row is (item i, reference day r, target day t = r + h):
  * history features use sales up to and including r only,
  * calendar, SNAP, event and price features describe the target day t (known in advance).
"direct"    : h is a feature (1..28); all 28 days are predicted from the forecast origin.
"recursive" : h = 1 always; predictions are fed back as history, one day at a time.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import H, TAB_DIR, Data

DEFAULTS = dict(
    objective="tweedie", tweedie_variance_power=1.1,
    learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1,
    lambda_l2=1.0, max_bin=255, verbosity=-1, seed=42,
)
# Settings compared in the design study on folds F3 and F4 (src/tune_lgbm.py), as changes to DEFAULTS.
DESIGN_CONFIGS = {
    "base (tweedie 1.1, 127 leaves)": {},
    "poisson loss": {"objective": "poisson"},
    "squared-error loss": {"objective": "regression"},
    "tweedie 1.5": {"tweedie_variance_power": 1.5},
    "31 leaves": {"num_leaves": 31},
    "511 leaves": {"num_leaves": 511},
    "train window 1 year": {"_train_days": 365},
    "train window 2 years": {"_train_days": 730},      # equals the base for "direct"
    "1 year + squared error": {"_train_days": 365, "objective": "regression"},
    "1 year + 31 leaves": {"_train_days": 365, "num_leaves": 31},
}
DESIGN_LEARNING_RATE, DESIGN_SAMPLES_PER_DAY = 0.04, 2
CATEGORICAL = ["item", "wday", "month", "event1", "type1", "event2", "event_next", "event_prev"]
ROLL = (7, 14, 28, 56, 182, 365)


# ---------------------------------------------------------------- known-in-advance features
class Known:
    """Calendar (per day) and price (per item and day) features for all 1969 days."""

    def __init__(self, data: Data):
        cal = data.cal
        names = sorted(set(cal.event_name_1.dropna()) | set(cal.event_name_2.dropna()))
        types = sorted(set(cal.event_type_1.dropna()) | set(cal.event_type_2.dropna()))
        code = lambda col, vocab: col.map({v: k + 1 for k, v in enumerate(vocab)}).fillna(0).to_numpy(np.int16)
        e1 = code(cal.event_name_1, names)
        self.day = {
            "wday": cal.wday.to_numpy(np.int8),
            "month": cal.month.to_numpy(np.int8),
            "mday": cal.date.dt.day.to_numpy(np.int8),
            "doy": cal.date.dt.dayofyear.to_numpy(np.int16),
            "year": cal.year.to_numpy(np.int16),
            "snap": cal.snap_TX.to_numpy(np.int8),
            "event1": e1,
            "type1": code(cal.event_type_1, types),
            "event2": code(cal.event_name_2, names),
            "event_next": np.r_[e1[1:], 0].astype(np.int16),
            "event_prev": np.r_[0, e1[:-1]].astype(np.int16),
        }
        P = pd.DataFrame(data.P.T)  # days x items
        self.price = {
            "price": data.P,
            "price_vs_mean": (P / P.expanding().mean()).to_numpy(np.float32).T,
            "price_vs_max": (P / P.expanding().max()).to_numpy(np.float32).T,
            "price_vs_8w": (P / P.rolling(56, min_periods=7).mean()).to_numpy(np.float32).T,
            "price_change_1w": (P / P.shift(7) - 1).to_numpy(np.float32).T,
        }


# ---------------------------------------------------------------------- history features
class History:
    """Cumulative sums over a sales history (n_items, L) for fast window statistics."""

    def __init__(self, hist: np.ndarray, release: np.ndarray):
        n, L = hist.shape
        days = np.arange(L)
        valid = days[None, :] >= release[:, None]
        z = np.where(valid, np.nan_to_num(hist), 0.0).astype(np.float64)
        pad = lambda a: np.concatenate([np.zeros((n, 1)), np.cumsum(a, axis=1)], axis=1)
        self.z, self.release = z, release
        self.cs, self.cs2 = pad(z), pad(z ** 2)
        self.cn, self.cz = pad(valid), pad(valid & (z == 0))
        self.last_sale = np.maximum.accumulate(np.where(z > 0, days[None, :], -1), axis=1)

    def value(self, i, d):
        """Sales of item i on day d; NaN if d is before release."""
        ok = d >= self.release[i]
        return np.where(ok, self.z[i, np.maximum(d, 0)], np.nan).astype(np.float32)

    def window(self, cum, i, r, w):
        lo = np.maximum(r + 1 - w, 0)
        count = self.cn[i, r + 1] - self.cn[i, lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (cum[i, r + 1] - cum[i, lo]) / count


def make_features(hs: History, known: Known, i: np.ndarray, r: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    h = t - r
    X = {"item": i.astype(np.int16), "h": h.astype(np.int8), "age": (t - hs.release[i]).astype(np.int16)}
    for k in range(7):
        X[f"lag{k}"] = hs.value(i, r - k)
    for w in ROLL:
        X[f"mean{w}"] = hs.window(hs.cs, i, r, w).astype(np.float32)
    m28 = hs.window(hs.cs, i, r, 28)
    X["std28"] = np.sqrt(np.maximum(hs.window(hs.cs2, i, r, 28) - m28 ** 2, 0)).astype(np.float32)
    X["zero_share28"] = hs.window(hs.cz, i, r, 28).astype(np.float32)
    X["zero_share182"] = hs.window(hs.cz, i, r, 182).astype(np.float32)
    ls = hs.last_sale[i, r]
    X["days_since_sale"] = np.where(ls >= 0, r - ls, np.nan).astype(np.float32)
    # same weekday as the target, most recent observations at or before r
    first = t - 7 * ((h + 6) // 7)
    same = np.stack([hs.value(i, first - 7 * k) for k in range(8)], axis=1)
    for k in range(4):
        X[f"same_wd{k + 1}"] = same[:, k]
    with np.errstate(invalid="ignore"):
        cnt = (~np.isnan(same)).astype(np.float32)
        filled = np.nan_to_num(same)
        X["same_wd_mean4"] = filled[:, :4].sum(1) / np.where(cnt[:, :4].sum(1) > 0, cnt[:, :4].sum(1), np.nan)
        X["same_wd_mean8"] = filled.sum(1) / np.where(cnt.sum(1) > 0, cnt.sum(1), np.nan)
    for name, arr in known.day.items():
        X[name] = arr[t]
    for name, arr in known.price.items():
        X[name] = arr[i, t]
    return pd.DataFrame(X)


# --------------------------------------------------------------------------- training
def training_index(data: Data, T: int, mode: str, train_days: int, samples_per_day: int,
                   rng: np.random.Generator):
    christmas = ((data.cal.month == 12) & (data.cal.date.dt.day == 25)).to_numpy()
    i_all, r_all, t_all = [], [], []
    for i in range(data.n_items):
        start = max(int(data.release[i]) + 1, T - train_days)
        t = np.arange(start, T)
        t = t[~christmas[t]]
        if mode == "direct":
            t = np.repeat(t, samples_per_day)
            h = rng.integers(1, H + 1, size=len(t))
        else:
            h = np.ones(len(t), dtype=int)
        r = t - h
        keep = r >= data.release[i]
        i_all.append(np.full(keep.sum(), i))
        r_all.append(r[keep])
        t_all.append(t[keep])
    return np.concatenate(i_all), np.concatenate(r_all), np.concatenate(t_all)


def fit_predict(data: Data, T: int, mode: str, *, params: dict | None = None, rounds: int = 1200,
                train_days: int | None = None, samples_per_day: int = 3, n_jobs: int = -1,
                known: Known | None = None, return_model: bool = False, drop: tuple[str, ...] = ()):
    """`drop` removes inputs by name (used by the ablation in analyze_inputs.py)."""
    known = known or Known(data)
    feats = lambda *a: make_features(*a).drop(columns=list(drop))
    train_days = train_days or (730 if mode == "direct" else 1095)
    p = {**DEFAULTS, **(params or {}), "num_threads": max(n_jobs, 0)}
    rng = np.random.default_rng(p["seed"])
    hist = data.Y[:, :T].astype(np.float64)

    i, r, t = training_index(data, T, mode, train_days, samples_per_day, rng)
    hs = History(hist, data.release)
    X = feats(hs, known, i, r, t)
    y = data.Y[i, t]
    categorical = [c for c in CATEGORICAL if c not in drop]
    booster = lgb.train(p, lgb.Dataset(X, label=y, categorical_feature=categorical), num_boost_round=rounds)
    del X

    items = np.arange(data.n_items)
    released = data.release < T
    f = np.zeros((data.n_items, H))
    if mode == "direct":
        ii = np.repeat(items[released], H)
        rr = np.full(len(ii), T - 1)
        tt = T + np.tile(np.arange(H), released.sum())
        f[released] = booster.predict(feats(hs, known, ii, rr, tt)).reshape(-1, H)
    else:
        ext = np.concatenate([hist, np.zeros((data.n_items, H))], axis=1)
        for step in range(H):
            hs = History(ext[:, : T + step], data.release)
            ii = items[released]
            rr = np.full(len(ii), T + step - 1)
            pred = booster.predict(feats(hs, known, ii, rr, rr + 1))
            ext[ii, T + step] = pred
            f[ii, step] = pred
    return (f, booster) if return_model else f


def tuned_settings(mode: str) -> dict:
    """The setting chosen for this mode by src/summarize_tuning.py (folds F3 and F4 only)."""
    choice = json.loads((TAB_DIR / "tuning_choice.json").read_text(encoding="utf-8"))[f"lgbm_{mode}"]
    cfg = dict(DESIGN_CONFIGS[choice["config"]])
    train_days = cfg.pop("_train_days", None)
    return dict(params={"learning_rate": DESIGN_LEARNING_RATE, **cfg}, rounds=choice["rounds"],
                train_days=train_days, samples_per_day=DESIGN_SAMPLES_PER_DAY)


def run_lgbm(data: Data, T: int, n_jobs: int = -1) -> dict[str, np.ndarray]:
    known = Known(data)
    return {f"LGBM_{mode}": fit_predict(data, T, mode, n_jobs=n_jobs, known=known, **tuned_settings(mode))
            for mode in ("direct", "recursive")}
