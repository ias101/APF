"""Merges the design-study results and picks one setting per model.

Rule (applied to folds F3 and F4 only): lowest mean overall score (wrmsse_2level).
LightGBM: one choice of (configuration, number of rounds) for each mode. Neural net: one loss.
Reads outputs/tables/lgbm_tuning_<fold>_<mode>.csv and nn_tuning_<fold>_<loss>.csv.
"""
from __future__ import annotations

import json

import pandas as pd

from common import TAB_DIR


def merged(pattern: str) -> pd.DataFrame:
    parts = sorted(TAB_DIR.glob(pattern))
    assert parts, f"no files match {pattern}"
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)


def mean_over_folds(t: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = t.groupby(keys).agg(score=("wrmsse_2level", "mean"), item=("wrmsse_item", "mean"),
                            total=("rmsse_total", "mean"), bias_pct=("bias_pct", "mean"),
                            folds=("fold", "nunique")).reset_index()
    assert (g.folds == 2).all(), "every setting needs both F3 and F4"
    return g.drop(columns="folds")


def main() -> None:
    lgbm = merged("lgbm_tuning_F*.csv")
    lgbm.to_csv(TAB_DIR / "lgbm_tuning.csv", index=False)
    table = mean_over_folds(lgbm, ["mode", "config", "rounds"])
    table.to_csv(TAB_DIR / "lgbm_tuning_mean.csv", index=False)
    print(table.pivot(index=["mode", "config"], columns="rounds", values="score").round(4).to_string())
    choice = {}
    for mode, g in table.groupby("mode"):
        best = g.loc[g.score.idxmin()]
        choice[f"lgbm_{mode}"] = {"config": best.config, "rounds": int(best.rounds),
                                  "score": round(float(best.score), 4), "bias_pct": round(float(best.bias_pct), 2)}

    nn = merged("nn_tuning_F*.csv")
    nn_table = mean_over_folds(nn, ["loss"])
    nn_table.to_csv(TAB_DIR / "nn_tuning_mean.csv", index=False)
    print("\nneural net\n" + nn_table.round(4).to_string(index=False))
    best = nn_table.loc[nn_table.score.idxmin()]
    choice["nn"] = {"loss": best.loss, "score": round(float(best.score), 4), "bias_pct": round(float(best.bias_pct), 2)}

    (TAB_DIR / "tuning_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print("\nchosen:", json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
