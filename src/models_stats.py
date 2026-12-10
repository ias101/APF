"""Per-series statistical models (statsforecast): ETS, ARIMA, Theta and intermittent-demand methods.

Each item is fitted on its own history from release onwards (at most the last two years).
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    ADIDA,
    IMAPA,
    TSB,
    AutoARIMA,
    AutoETS,
    CrostonSBA,
    DynamicOptimizedTheta,
    SeasonalExponentialSmoothingOptimized,
    SimpleExponentialSmoothingOptimized,
    WindowAverage,
)

from common import H, Data

warnings.filterwarnings("ignore")
MAX_HISTORY = 730


def long_frame(data: Data, T: int, max_history: int = MAX_HISTORY) -> pd.DataFrame:
    parts = []
    for i in range(data.n_items):
        start = max(int(data.release[i]), T - max_history)
        if T - start < 1:
            continue
        parts.append(pd.DataFrame({
            "unique_id": i, "ds": np.arange(start + 1, T + 1), "y": data.Y[i, start:T].astype(np.float64)}))
    return pd.concat(parts, ignore_index=True)


def stat_models() -> list:
    return [
        SimpleExponentialSmoothingOptimized(alias="SES"),
        SeasonalExponentialSmoothingOptimized(season_length=7, alias="SeasonalES"),
        AutoETS(season_length=7, alias="ETS"),
        DynamicOptimizedTheta(season_length=7, alias="Theta"),
        CrostonSBA(alias="CrostonSBA"),
        TSB(alpha_d=0.2, alpha_p=0.2, alias="TSB"),
        IMAPA(alias="IMAPA"),
        ADIDA(alias="ADIDA"),
        AutoARIMA(season_length=7, alias="ARIMA"),
    ]


def run_stats(data: Data, T: int, models: list | None = None, n_jobs: int = -1) -> dict[str, np.ndarray]:
    models = models or stat_models()
    sf = StatsForecast(models=models, freq=1, n_jobs=n_jobs, fallback_model=WindowAverage(window_size=1, alias="fb"))
    fc = sf.forecast(df=long_frame(data, T), h=H)
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    out = {}
    for m in models:
        name = repr(m)
        arr = np.zeros((data.n_items, H))
        wide = fc.pivot(index="unique_id", columns="ds", values=name)
        arr[wide.index.values.astype(int)] = wide.values
        out[name] = np.nan_to_num(arr)
    return out
