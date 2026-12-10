"""Rolling-origin runs. Usage:  python src/run_cv.py <group> [<group> ...] [--folds F1,F2] [--jobs N]

groups: baseline, stats, lgbm, nn, total. Forecasts are saved to outputs/forecasts/<fold>/<model>.npy.
"""
from __future__ import annotations

import argparse
import json
import time

from common import CV_FOLDS, TAB_DIR, load_data, origin_of, save_fc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=["baseline", "stats", "lgbm", "nn", "total"])
    ap.add_argument("--folds", default=",".join(CV_FOLDS))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    data = load_data()
    for fold in args.folds.split(","):
        T = origin_of(fold)
        for group in args.groups:
            t0 = time.time()
            if group == "baseline":
                from models_baseline import run_baselines
                out = run_baselines(data.Y, T)
            elif group == "stats":
                from models_stats import run_stats
                out = run_stats(data, T, n_jobs=args.jobs)
            elif group == "lgbm":
                from models_lgbm import run_lgbm
                out = run_lgbm(data, T, n_jobs=args.jobs)
            elif group == "nn":
                from models_nn import run_nn
                choice = json.loads((TAB_DIR / "tuning_choice.json").read_text(encoding="utf-8"))["nn"]
                out = run_nn(data, T, loss_name=choice["loss"])
            else:
                from models_total import run_total
                out = run_total(data, T)
            for name, f in out.items():
                save_fc(fold, name, f)
            print(f"[{fold}] {group}: {', '.join(out)}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
