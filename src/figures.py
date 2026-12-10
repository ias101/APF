"""Figures for the modelling part of the talk.  Usage: python src/figures.py [timeline] [cv] [test]"""
from __future__ import annotations

import json
import sys

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from common import CV_FOLDS, H, TAB_DIR, TEST_ORIGIN, load_calendar, load_data, load_eval, load_fc
from plotting import BASE, BLUE, BLUE_LIGHT, GRAY, INK, INK2, ORANGE, new_fig, save

NAMES = {
    "Naive": "Naive", "SNaive7": "Seasonal naive", "MA28": "28-day mean", "SWA4": "Same-weekday mean, 4 wk",
    "SWA8": "Same-weekday mean, 8 wk", "SES": "Simple exp. smoothing", "SeasonalES": "Seasonal exp. smoothing",
    "ETS": "ETS (auto)", "Theta": "Dynamic Theta", "ARIMA": "ARIMA (auto)", "CrostonSBA": "Croston (SBA)",
    "TSB": "TSB", "IMAPA": "IMAPA", "ADIDA": "ADIDA", "LGBM_direct": "LightGBM, direct",
    "LGBM_recursive": "LightGBM, recursive", "NeuralNet": "Neural net", "Ens_LGBM": "Average of 2 LightGBM",
    "Ens_ML": "Average of 2 LightGBM + net", "Ens_ML_ETS": "Average of ML + ETS",
    "Ens_ML_rec": "ML average, reconciled",
}


def selection() -> dict:
    return json.loads((TAB_DIR / "selection.json").read_text(encoding="utf-8"))


def timeline() -> None:
    cal = load_calendar()
    day = lambda k: cal.date.iat[k - 1]
    rows = [(f"Fold {i + 1}", T) for i, T in enumerate(CV_FOLDS.values())] + [("Test", TEST_ORIGIN)]
    fig, ax = new_fig(1728, 460)
    start = pd.Timestamp("2014-10-01")
    for y, (name, T) in enumerate(rows):
        ax.barh(y, (day(T) - start).days, left=start, color="#dcdcdc", height=0.56)
        color = ORANGE if name == "Test" else BLUE
        ax.barh(y, H, left=day(T + 1), color=color, height=0.56)
        ax.text(day(T + H) + pd.Timedelta(days=6), y, f"{day(T + 1):%d %b} to {day(T + H):%d %b %Y}",
                va="center", fontsize=15, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(start, pd.Timestamp("2016-10-20"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color="#dcdcdc", label="History used for training (starts Jan 2011)"),
                       Patch(color=BLUE, label="28 days forecast and scored"),
                       Patch(color=ORANGE, label="Final test, used once")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3)
    save(fig, "val_timeline")


def cv_results() -> None:
    table = pd.read_csv(TAB_DIR / "cv_summary.csv", index_col=0)
    scores = pd.read_csv(TAB_DIR / "cv_scores_by_fold.csv")
    sel = selection()["selected"]
    bench = selection()["benchmark"]
    best_stat = table[table.group == "Statistical"].wrmsse_2level.idxmin()
    show = ["SNaive7", bench, best_stat, "LGBM_direct", "LGBM_recursive", "NeuralNet", sel]
    show = list(dict.fromkeys(show))
    vals = table.loc[show, "wrmsse_2level"]

    fig, (a1, a2) = new_fig(1728, 560, 1, 2, width_ratios=[1.35, 1])
    colors = [BLUE if m == sel else (INK2 if m == bench else GRAY) for m in show]
    labels = [NAMES[m] + ("  (benchmark)" if m == bench else "") for m in show]
    a1.barh(labels, vals.values, color=colors, height=0.66)
    a1.invert_yaxis()
    a1.axvline(vals[bench], color=INK2, lw=1)
    for y, v in enumerate(vals.values):
        a1.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=16,
                fontweight="bold" if show[y] == sel else "normal")
    a1.set_xlim(0, vals.max() * 1.12)
    a1.grid(axis="y", visible=False)
    a1.set_title("Mean score over 5 folds (WRMSSE, lower is better)")
    a1.set_xticks([])
    a1.spines["bottom"].set_visible(False)

    wide = scores.pivot(index="model", columns="fold", values="wrmsse_2level")
    x = np.arange(wide.shape[1])
    for k in x:
        a2.plot([k, k], [wide.loc[bench].iat[k], wide.loc[sel].iat[k]], color=BASE, lw=3, zorder=1)
    a2.scatter(x, wide.loc[bench], s=170, color=INK2, ec="white", lw=2, zorder=3, label="Benchmark")
    a2.scatter(x, wide.loc[sel], s=170, color=BLUE, ec="white", lw=2, zorder=3, label="Selected model")
    for k in x:
        gain = 100 * (wide.loc[sel].iat[k] / wide.loc[bench].iat[k] - 1)
        a2.text(k, min(wide.loc[sel].iat[k], wide.loc[bench].iat[k]) - 0.06, f"{gain:+.0f}%",
                ha="center", fontsize=16)
    tuned = {"F3", "F4"}
    a2.set_xticks(x, [f"Fold {k + 1}*" if f"F{k + 1}" in tuned else f"Fold {k + 1}" for k in x])
    a2.set_xlabel("* also used to tune the model settings", fontsize=14)
    a2.set_xlim(-0.5, len(x) - 0.5)
    a2.set_ylim(min(wide.loc[sel].min(), wide.loc[bench].min()) - 0.14,
                max(wide.loc[sel].max(), wide.loc[bench].max()) + 0.12)
    a2.legend(loc="upper right", ncols=1)
    a2.set_title("Fold by fold: selected vs benchmark")
    save(fig, "res_cv")

    week = pd.read_csv(TAB_DIR / "cv_by_week.csv", index_col=0)
    cls = pd.read_csv(TAB_DIR / "cv_by_class.csv", index_col=0)
    fig, (a1, a2) = new_fig(1728, 600, 1, 2)
    style = {bench: (INK2, "o"), sel: (BLUE, "o"), "ARIMA": (ORANGE, "s")}
    for m, (c, mk) in style.items():
        if m in week.index:
            a1.plot([1, 2, 3, 4], week.loc[m], color=c, marker=mk, ms=10, mec="white", mew=2, lw=2.2, label=NAMES[m])
    a1.set_xticks([1, 2, 3, 4], ["Days 1-7", "Days 8-14", "Days 15-21", "Days 22-28"])
    a1.set_title("Item WRMSSE by forecast week")
    a1.legend(loc="upper left")
    a1.margins(y=0.2)
    order = ["smooth", "erratic", "intermittent", "lumpy"]
    width = 0.26
    for j, (m, (c, _)) in enumerate(style.items()):
        if m in cls.index:
            a2.bar(np.arange(4) + (j - 1) * width, cls.loc[m, order], width=width - 0.03, color=c, label=NAMES[m])
    a2.set_xticks(np.arange(4), [o.title() for o in order])
    a2.set_title("Mean RMSSE by demand pattern")
    a2.legend(loc="upper right")
    a2.set_ylim(0, cls.loc[list(m for m in style if m in cls.index), order].max().max() * 1.35)
    save(fig, "res_breakdown")


def test_results() -> None:
    data = load_data()
    actual = load_eval(data)
    info = selection()
    sel, bench = info["selected"], info["benchmark"]
    dates = data.cal.date.iloc[TEST_ORIGIN:TEST_ORIGIN + H]
    hist_dates = data.cal.date.iloc[TEST_ORIGIN - 56:TEST_ORIGIN]
    total_hist = np.nansum(data.Y[:, TEST_ORIGIN - 56:TEST_ORIGIN], axis=0)
    fig, ax = new_fig(1728, 560)
    ax.plot(hist_dates, total_hist, color=GRAY, lw=2, label="History")
    ax.plot(dates, actual.sum(axis=0), color=INK, lw=2.6, label="Actual")
    ax.plot(dates, load_fc("TEST", sel).sum(axis=0), color=BLUE, lw=2.6, label="Selected model")
    ax.plot(dates, load_fc("TEST", bench).sum(axis=0), color=ORANGE, lw=2.2, label="Benchmark")
    ax.axvline(dates.iloc[0] - pd.Timedelta(hours=12), color=BASE, lw=1.2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Units sold per day (all 823 items)")
    ax.margins(y=0.15)
    ax.legend(loc="upper left", ncols=4)
    save(fig, "res_test_total")


if __name__ == "__main__":
    what = sys.argv[1:] or ["timeline", "cv"]
    if "timeline" in what:
        timeline()
    if "cv" in what:
        cv_results()
    if "test" in what:
        test_results()
