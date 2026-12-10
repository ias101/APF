"""Forecasts of the store-department TOTAL, used to test top-down reconciliation.

TotalETS    : exponential smoothing with weekly seasonality.
TotalDynReg : regression on SNAP, event dummies and yearly Fourier terms with ARIMA errors
              (dynamic harmonic regression).
Output arrays have shape (1, 28).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS

from common import H, Data

warnings.filterwarnings("ignore")


def regressors(data: Data) -> pd.DataFrame:
    cal = data.cal
    X = {"snap": cal.snap_TX.astype(float)}
    # events with a clear effect in the EDA get their own dummy
    for name in ["SuperBowl", "LaborDay", "IndependenceDay", "ColumbusDay", "Halloween", "NewYear",
                 "Thanksgiving", "MemorialDay", "Mother's day", "Ramadan starts"]:
        X[name] = ((cal.event_name_1 == name) | (cal.event_name_2 == name)).astype(float)
    X["christmas"] = ((cal.month == 12) & (cal.date.dt.day == 25)).astype(float)
    doy = cal.date.dt.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    for k in (1, 2, 3):
        X[f"sin{k}"], X[f"cos{k}"] = np.sin(k * doy), np.cos(k * doy)
    return pd.DataFrame(X)


def run_total(data: Data, T: int, history: int = 1095) -> dict[str, np.ndarray]:
    total = np.nansum(data.Y[:, :T], axis=0).astype(float)
    X = regressors(data)
    start = max(0, T - history)
    base = pd.DataFrame({"unique_id": 0, "ds": np.arange(start + 1, T + 1), "y": total[start:T]})
    train = pd.concat([base, X.iloc[start:T].reset_index(drop=True)], axis=1)
    future = pd.concat([pd.DataFrame({"unique_id": 0, "ds": np.arange(T + 1, T + H + 1)}),
                        X.iloc[T:T + H].reset_index(drop=True)], axis=1)
    ets = StatsForecast(models=[AutoETS(season_length=7, alias="ETS")], freq=1).forecast(df=base, h=H)
    reg = StatsForecast(models=[AutoARIMA(season_length=7, alias="DR")], freq=1).forecast(df=train, h=H, X_df=future)
    return {"TotalETS": ets["ETS"].to_numpy()[None, :], "TotalDynReg": reg["DR"].to_numpy()[None, :]}


def reconcile_top_down(item_fc: np.ndarray, total_fc: np.ndarray) -> np.ndarray:
    """Scale item forecasts day by day so that they add up to the total forecast."""
    bu = item_fc.sum(axis=0)
    return item_fc * (np.ravel(total_fc) / np.maximum(bu, 1e-9))
