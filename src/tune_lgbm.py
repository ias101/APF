"""Small LightGBM design study on folds F3 and F4 only (F5 and the evaluation file stay untouched).

One factor is changed at a time relative to the default. Each model is trained once with the
maximum number of rounds and scored at several checkpoints.
Output: outputs/tables/lgbm_tuning.csv
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import CV_FOLDS, H, TAB_DIR, Scorer, load_data
from models_lgbm import (CATEGORICAL, DEFAULTS, DESIGN_CONFIGS, DESIGN_LEARNING_RATE, DESIGN_SAMPLES_PER_DAY,
                         History, Known, make_features, training_index)

CHECKPOINTS = (150, 300, 600, 900, 1200)
CONFIGS = DESIGN_CONFIGS


def predict(booster, data, known, hist, T, mode, n_iter):
    items = np.flatnonzero(data.release < T)
    f = np.zeros((data.n_items, H))
    if mode == "direct":
        hs = History(hist, data.release)
        ii = np.repeat(items, H)
        tt = T + np.tile(np.arange(H), len(items))
        X = make_features(hs, known, ii, np.full(len(ii), T - 1), tt)
        f[items] = booster.predict(X, num_iteration=n_iter).reshape(-1, H)
        return f
    ext = np.concatenate([hist, np.zeros((data.n_items, H))], axis=1)
    for step in range(H):
        hs = History(ext[:, : T + step], data.release)
        rr = np.full(len(items), T + step - 1)
        p = booster.predict(make_features(hs, known, items, rr, rr + 1), num_iteration=n_iter)
        ext[items, T + step] = p
        f[items, step] = p
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--folds", default="F3,F4")
    ap.add_argument("--configs", default=";".join(CONFIGS))
    ap.add_argument("--modes", default="direct,recursive")
    ap.add_argument("--out", default="lgbm_tuning.csv",
                    help="file name in outputs/tables; give each parallel job its own file")
    ap.add_argument("--checkpoints", default=",".join(map(str, CHECKPOINTS)), help="numbers of rounds to score")
    args = ap.parse_args()
    checkpoints = [int(x) for x in args.checkpoints.split(",")]
    data = load_data()
    known = Known(data)
    out = TAB_DIR / args.out
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["fold"], r["mode"], r["config"]) for r in rows}
    for fold in args.folds.split(","):
        T = CV_FOLDS[fold]
        scorer = Scorer(data, T)
        hist = data.Y[:, :T].astype(np.float64)
        hs = History(hist, data.release)
        for mode in args.modes.split(","):
            for name, cfg in CONFIGS.items():
                if not any(name.startswith(c) for c in args.configs.split(";")) or (fold, mode, name) in done:
                    continue
                if mode == "direct" and name == "train window 2 years":
                    continue
                t0 = time.time()
                cfg = dict(cfg)
                train_days = cfg.pop("_train_days", 730 if mode == "direct" else 1095)
                p = {**DEFAULTS, "learning_rate": DESIGN_LEARNING_RATE, **cfg, "num_threads": args.jobs}
                rng = np.random.default_rng(p["seed"])
                i, r, t = training_index(data, T, mode, train_days, DESIGN_SAMPLES_PER_DAY, rng)
                X = make_features(hs, known, i, r, t)
                booster = lgb.train(p, lgb.Dataset(X, label=data.Y[i, t], categorical_feature=CATEGORICAL),
                                    num_boost_round=max(checkpoints))
                del X
                for n in checkpoints:
                    s = scorer.score(predict(booster, data, known, hist, T, mode, n))
                    rows.append({"fold": fold, "mode": mode, "config": name, "rounds": n, **s})
                pd.DataFrame(rows).to_csv(out, index=False)
                best = min(rows[-len(checkpoints):], key=lambda x: x["wrmsse_2level"])
                print(f"{fold} {mode:9s} {name:32s} best at {best['rounds']} rounds: item={best['wrmsse_item']:.4f}"
                      f" total={best['rmsse_total']:.4f} bias={best['bias_pct']:+.1f}% ({time.time() - t0:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    main()
