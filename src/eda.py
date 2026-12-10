"""Exploratory data analysis on the training window d_1..d_1913 only.

Writes figures to outputs/figures and the quoted numbers to outputs/tables/eda_summary.json.
"""
from __future__ import annotations

import json

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

from common import TAB_DIR, load_data
from plotting import AQUA, BASE, BLUE, BLUE_LIGHT, GRAY, INK, INK2, ORANGE, RED, new_fig, save

T = 1913
data = load_data()
cal = data.cal.iloc[:T].copy()
Y = np.nan_to_num(data.Y[:, :T])
P = data.P[:, :T]
active = np.arange(T)[None, :] >= data.release[:, None]
total = Y.sum(axis=0)
cal["total"] = total
stats: dict = {}
comma = FuncFormatter(lambda v, _: f"{v:,.0f}")

# ------------------------------------------------------------------ 1. total series
fig, ax = new_fig(1728, 600)
roll = pd.Series(total).rolling(28, center=True).mean()
ax.plot(cal.date, total, color=BLUE_LIGHT, lw=0.9, label="Daily units")
ax.plot(cal.date, roll, color="#0f4a96", lw=2.4, label="28-day moving average")
xmas = cal[(cal.month == 12) & (cal.date.dt.day == 25)]
ax.scatter(xmas.date, xmas.total, s=70, color=ORANGE, zorder=3, label="25 December")
ax.annotate("Christmas: stores closed\n(1 to 4 units)", xy=(xmas.date.iloc[1], xmas.total.iloc[1] + 40),
            xytext=(pd.Timestamp("2013-02-15"), 300), fontsize=16, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
peak = int(np.argmax(total))
ax.annotate(f"{cal.date.iat[peak]:%d %b %Y}: {total[peak]:,.0f} units\n(one-day surge, no event listed)",
            xy=(cal.date.iat[peak], total[peak]), xytext=(pd.Timestamp("2013-09-20"), 3500), fontsize=16, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
ax.set_ylim(0, 4400)
ax.set_ylabel("Units sold per day")
ax.yaxis.set_major_formatter(comma)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(loc="upper left", ncols=3)
save(fig, "eda_total_series")

stats["n_days_train"] = T
stats["total_units"] = int(total.sum())
stats["mean_daily_units"] = float(round(total.mean()))
stats["mean_by_year"] = {int(k): float(round(v)) for k, v in cal.groupby("year").total.mean().items()}
stats["mean_by_month"] = {int(k): float(round(v)) for k, v in cal.groupby("month").total.mean().items()}
stats["christmas_units"] = [int(v) for v in xmas.total]

# ------------------------------------------------------------- 2. weekday and SNAP
c = cal[~((cal.month == 12) & (cal.date.dt.day == 25))].copy()
c["dom"] = c.date.dt.day
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
wd = c.groupby("weekday").total.mean().reindex(order)
dom = c.groupby("dom").total.mean()
snap_days = sorted(c.loc[c.snap_TX == 1, "dom"].unique())

fig, (a1, a2) = new_fig(1728, 600, 1, 2, width_ratios=[1, 2.1])
cols = [BLUE if d in ("Saturday", "Sunday") else BLUE_LIGHT for d in order]
a1.bar([d[:3] for d in order], wd.values, color=cols, width=0.7)
for i in (2, 6):
    a1.text(i, wd.values[i] + 25, f"{wd.values[i]:,.0f}", ha="center", fontsize=16, color=INK)
a1.set_title("Mean units per day, by weekday")
a1.set_ylim(0, 2150)
a1.yaxis.set_major_formatter(comma)

cols = [ORANGE if d in snap_days else GRAY for d in dom.index]
a2.bar(dom.index, dom.values, color=cols, width=0.72)
a2.set_title("Mean units per day, by day of month")
a2.set_ylim(0, 2150)
a2.set_xlim(0.3, 31.7)
a2.set_xticks([1, 3, 5, 7, 9, 11, 13, 15, 20, 25, 31])
a2.yaxis.set_major_formatter(comma)
from matplotlib.patches import Patch  # noqa: E402

a2.legend(handles=[Patch(color=ORANGE, label="SNAP day in Texas"), Patch(color=GRAY, label="Not a SNAP day")],
          loc="upper right", ncols=2)
save(fig, "eda_week_snap")

stats["mean_by_weekday"] = {k: float(round(v)) for k, v in wd.items()}
stats["weekend_vs_midweek_pct"] = float(round(100 * (wd[["Saturday", "Sunday"]].mean() /
                                           wd[["Tuesday", "Wednesday", "Thursday"]].mean() - 1), 1))
stats["snap_days_of_month"] = [int(v) for v in snap_days]
stats["snap_uplift_pct"] = float(round(100 * (c[c.snap_TX == 1].total.mean() / c[c.snap_TX == 0].total.mean() - 1), 1))
early = c[c.dom <= 15]
g = early.groupby(["weekday", "snap_TX"]).total.mean().unstack()
w = early[early.snap_TX == 1].weekday.value_counts(normalize=True)
stats["snap_uplift_within_days_1_15_pct"] = float(round(100 * ((g[1] / g[0] - 1) * w).sum(), 1))

# ------------------------------------------------------------- 3. events and price
is_ev = (cal.event_name_1.notna() | cal.event_name_2.notna()).values
rows = []
for i in np.flatnonzero(is_ev):
    nb = [i + 7 * k for k in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= i + 7 * k < T and not is_ev[i + 7 * k]]
    if nb:
        rows.append((cal.event_name_1.iat[i], total[i] / total[nb].mean() - 1))
ev = pd.DataFrame(rows, columns=["event", "effect"]).groupby("event").effect.agg(["mean", "count"])
ev.sort_values("mean").to_csv(TAB_DIR / "eda_event_effects.csv")
show = ["LaborDay", "SuperBowl", "ColumbusDay", "IndependenceDay", "MemorialDay",
        "Ramadan starts", "Mother's day", "NewYear", "Halloween"]
labels = {"LaborDay": "Labor Day", "SuperBowl": "Super Bowl", "ColumbusDay": "Columbus Day",
          "IndependenceDay": "4th of July", "MemorialDay": "Memorial Day *", "Ramadan starts": "Ramadan starts *",
          "Mother's day": "Mother's Day", "NewYear": "New Year", "Halloween": "Halloween"}
s = ev.loc[show, "mean"].sort_values() * 100

# price-cut event study on full Walmart weeks
wk = cal.wm_yr_wk.values
weeks = [w_ for w_ in pd.unique(wk) if (wk == w_).sum() == 7]
S = np.stack([Y[:, wk == w_].sum(axis=1) for w_ in weeks], axis=1)
Pw = np.stack([P[:, wk == w_][:, 0] for w_ in weeks], axis=1)
windows, discounts, items_hit = [], [], set()
for i in range(data.n_items):
    for k in range(4, len(weeks) - 4):
        base = Pw[i, k - 4:k]
        if np.isnan(base).any() or np.ptp(base) > 0 or np.isnan(Pw[i, k]):
            continue
        if Pw[i, k] <= 0.9 * base[0] and S[i, k - 4:k].sum() >= 4:
            windows.append(S[i, k - 4:k + 5])
            discounts.append(Pw[i, k] / base[0] - 1)
            items_hit.add(i)
windows = np.stack(windows)
idx = 100 * windows.sum(axis=0) / (windows[:, :4].sum() / 4)

fig, (a1, a2) = new_fig(1728, 600, 1, 2, width_ratios=[1.05, 1])
a1.barh([labels[n] for n in s.index], s.values, color=[BLUE if v > 0 else RED for v in s.values], height=0.65)
a1.axvline(0, color=BASE, lw=1)
a1.grid(axis="y", visible=False)
a1.grid(axis="x", visible=True)
for y_, v in enumerate(s.values):
    a1.text(v + (0.6 if v >= 0 else -0.6), y_, f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right", fontsize=15)
a1.set_xlim(-21, 31)
a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
a1.set_title("Sales on event days vs same weekday nearby")

xs = np.arange(-4, 5)
a2.plot(xs, idx, color=BLUE, lw=2.4, marker="o", ms=9, mec="white", mew=2)
a2.axvline(-0.5, color=INK2, lw=1)
a2.text(-0.35, 134, "price cut starts", fontsize=15, color=INK2)
a2.axhline(100, color=BASE, lw=1)
for k in (4, 6, 8):
    a2.text(xs[k], idx[k] + 4, f"{idx[k]:.0f}", ha="center", fontsize=15)
a2.set_ylim(60, 140)
a2.set_xticks(xs, [f"{v:+d}" if v else "0" for v in xs])
a2.set_xlabel("Weeks relative to the price cut")
a2.set_title("Units around a price cut (4 weeks before = 100)")
save(fig, "eda_events_price")

weekly_pairs = ~np.isnan(Pw[:, 1:]) & ~np.isnan(Pw[:, :-1])
changed = weekly_pairs & (Pw[:, 1:] != Pw[:, :-1])
stats["event_effect_pct"] = {k: float(round(100 * v, 1)) for k, v in ev["mean"].items()}
stats["price_change_share_item_weeks_pct"] = float(round(100 * changed.sum() / weekly_pairs.sum(), 2))
stats["price_cut_events"] = int(len(windows))
stats["price_cut_items"] = int(len(items_hit))
stats["price_cut_median_discount_pct"] = float(round(-100 * np.median(discounts)))
stats["price_cut_index_week_m4_p4"] = [float(round(v)) for v in idx]

# ------------------------------------------------- 4. intermittency and concentration
n_act = active.sum(axis=1)
n_nz = ((Y > 0) & active).sum(axis=1)
adi = n_act / np.maximum(n_nz, 1)
cv2 = np.array([(y[y > 0].std() / y[y > 0].mean()) ** 2 for y in Y])
cls = np.select(
    [(adi < 1.32) & (cv2 < 0.49), (adi >= 1.32) & (cv2 < 0.49), (adi < 1.32) & (cv2 >= 0.49)],
    ["smooth", "intermittent", "erratic"], "lumpy")
pd.DataFrame({"item_id": data.items, "adi": adi, "cv2": cv2, "class": cls}).to_csv(
    TAB_DIR / "item_classes.csv", index=False)
counts = pd.Series(cls).value_counts()

units = Y.sum(axis=1)
cum = np.sort(units)[::-1].cumsum() / units.sum()
share_items = np.arange(1, len(units) + 1) / len(units)
k50 = int(np.searchsorted(cum, 0.5) + 1)
k80 = int(np.searchsorted(cum, 0.8) + 1)

fig, (a1, a2) = new_fig(1728, 600, 1, 2, width_ratios=[1.25, 1])
a1.scatter(adi, np.maximum(cv2, 0.02), s=22, color=BLUE, alpha=0.45, lw=0)
a1.set_xscale("log")
a1.set_yscale("log")
a1.axvline(1.32, color=INK2, lw=1)
a1.axhline(0.49, color=INK2, lw=1)
a1.set_xlim(0.95, 40)
a1.set_ylim(0.04, 20)
a1.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
a1.set_yticks([0.1, 0.5, 1, 5, 10], ["0.1", "0.5", "1", "5", "10"])
a1.minorticks_off()
a1.grid(visible=False)
for x_, y_, name, ha in [(1.0, 13, "erratic", "left"), (36, 13, "lumpy", "right"),
                         (1.0, 0.052, "smooth", "left"), (36, 0.052, "intermittent", "right")]:
    a1.text(x_, y_, f"{name.title()}  {counts.get(name, 0)}", ha=ha, fontsize=17, fontweight="semibold",
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
a1.set_xlabel("Average days between sales (ADI)")
a1.set_ylabel("CV² of sale size")
a1.set_title("Demand pattern of the 823 items")

a2.plot(np.r_[0, share_items] * 100, np.r_[0, cum] * 100, color=BLUE, lw=2.6)
a2.plot([0, 100], [0, 100], color=GRAY, lw=1.2)
for k, lab in ((k50, "50%"), (k80, "80%")):
    x_, y_ = 100 * k / len(units), 100 * cum[k - 1]
    a2.scatter([x_], [y_], s=90, color=BLUE, ec="white", lw=2, zorder=3)
    a2.annotate(f"{k} items = {lab} of units", xy=(x_, y_), xytext=(x_ + 8, y_ - 9), fontsize=16)
a2.text(63, 55, "if all items sold equally", fontsize=15, color=INK2, rotation=0)
a2.set_xlim(0, 100)
a2.set_ylim(0, 104)
a2.set_xticks([20, 40, 60, 80, 100])
a2.xaxis.set_major_formatter(PercentFormatter(100, 0))
a2.yaxis.set_major_formatter(PercentFormatter(100, 0))
a2.set_xlabel("Share of items (best sellers first)")
a2.set_title("Share of all units sold")
save(fig, "eda_intermittency")

stats["class_counts"] = {k: int(v) for k, v in counts.items()}
stats["zero_share_after_release_pct"] = float(round(100 * (1 - n_nz.sum() / active.sum()), 1))
stats["zero_share_raw_pct"] = float(round(100 * (Y == 0).mean(), 1))
stats["median_item_daily_units"] = float(round(np.median(units / n_act), 2))
stats["items_for_50pct_units"] = k50
stats["items_for_80pct_units"] = k80


# ----------------------------------------------------------- 5. example item series
def max_zero_run(y):
    best = cur = start = best_start = 0
    for t, v in enumerate(y):
        if v == 0:
            start = t if cur == 0 else start
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


runs = [max_zero_run(Y[i, data.release[i]:]) for i in range(data.n_items)]
top = int(max((i for i in range(data.n_items) if runs[i][0] < 14), key=lambda i: units[i]))
med_pool = np.flatnonzero((cls == "intermittent") & (data.release == 0))
slow = int(med_pool[np.argsort(units[med_pool])[len(med_pool) // 2]])
gap_pool = [i for i in range(data.n_items)
            if data.release[i] == 0 and units[i] / T > 4 and runs[i][0] >= 90 and 400 < runs[i][1] < 1400]
gap = int(max(gap_pool, key=lambda i: units[i]))
new_pool = np.flatnonzero((data.release > 900) & (data.release < 1300))
new = int(new_pool[np.argmax(units[new_pool] / (T - data.release[new_pool]))])

fig, axes = new_fig(1728, 620, 2, 2)
panels = [(top, "Best seller: sells every day"), (slow, "Typical slow item: mostly 0, 1 or 2 units"),
          (gap, "Long gap: probably out of stock"), (new, "New product: no history before launch")]
for ax, (i, title) in zip(axes.ravel(), panels):
    y = np.where(np.arange(T) >= data.release[i], Y[i], np.nan)
    ax.plot(cal.date, y, color=BLUE, lw=0.8)
    ax.set_title(f"{data.items[i]}  ·  {title}", fontsize=17)
    ax.set_xlim(cal.date.iloc[0], cal.date.iloc[-1])
    ax.set_ylim(0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "eda_examples")

stats["example_items"] = {"top": data.items[top], "slow": data.items[slow], "gap": data.items[gap], "new": data.items[new]}
stats["items_released_after_start"] = int((data.release > 0).sum())
stats["items_with_28day_zero_run"] = int(sum(r[0] >= 28 for r in runs))

# ----------------------------------------------------------- 6. ACF and STL (backup)
series = pd.Series(total, index=pd.DatetimeIndex(cal.date))
clean = series.copy()
clean[(clean.index.month == 12) & (clean.index.day == 25)] = np.nan
clean = clean.interpolate()
res = STL(clean, period=7, seasonal=35, trend=91, robust=True).fit()
r = acf(total, nlags=35)

fig, axes = new_fig(1728, 700, 2, 2)
a = axes[0, 0]
a.bar(np.arange(1, 36), r[1:], color=[BLUE if k % 7 == 0 else BLUE_LIGHT for k in range(1, 36)], width=0.7)
a.set_title("Autocorrelation of daily total (peaks every 7 days)")
a.set_xticks([1, 7, 14, 21, 28, 35])
a.set_xlabel("Lag (days)")
a = axes[0, 1]
a.plot(res.trend.index, res.trend.values, color="#0f4a96", lw=2)
a.set_title("STL trend and yearly pattern")
a.yaxis.set_major_formatter(comma)
a = axes[1, 0]
a.plot(res.seasonal["2016-03-01":"2016-04-24"], color=BLUE, lw=2)
a.axhline(0, color=BASE, lw=1)
a.set_title("STL weekly component (last 8 weeks)")
a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
a = axes[1, 1]
a.plot(res.resid.index, res.resid.values, color=BLUE, lw=0.8)
a.set_title("STL remainder (events, SNAP, noise)")
for a in (axes[0, 1], axes[1, 1]):
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "eda_acf_stl")

stats["acf_total"] = {str(k): float(round(r[k], 2)) for k in (1, 7, 14, 28)}
var_r = res.resid.var()
stats["stl_weekly_strength"] = float(round(max(0, 1 - var_r / (res.resid + res.seasonal).var()), 2))
stats["stl_trend_strength"] = float(round(max(0, 1 - var_r / (res.resid + res.trend).var()), 2))

(TAB_DIR / "eda_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print(json.dumps(stats, indent=1))
