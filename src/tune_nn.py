"""Neural net loss comparison on folds F3 and F4 only (same folds as the LightGBM design study).

Usage:  python src/tune_nn.py --fold F3 --loss squared
Output: outputs/tables/nn_tuning_<fold>_<loss>.csv
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from common import CV_FOLDS, TAB_DIR, Scorer, load_data
from models_nn import run_nn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["F3", "F4"])
    ap.add_argument("--loss", required=True, choices=["tweedie", "squared"])
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    data = load_data()
    T = CV_FOLDS[args.fold]
    t0 = time.time()
    forecast = run_nn(data, T, steps=args.steps, loss_name=args.loss)["NeuralNet"]
    s = Scorer(data, T).score(forecast)
    row = {"fold": args.fold, "loss": args.loss, "steps": args.steps, **s}
    pd.DataFrame([row]).to_csv(TAB_DIR / f"nn_tuning_{args.fold}_{args.loss}.csv", index=False)
    print(f"{args.fold} nn {args.loss:8s} item={s['wrmsse_item']:.4f} total={s['rmsse_total']:.4f}"
          f" bias={s['bias_pct']:+.1f}% ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
