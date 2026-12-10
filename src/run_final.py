"""One-shot test on the evaluation window and submission files.

Run only after outputs/tables/selection.json exists (written by evaluate.py). The TEST forecasts
must already have been produced from d_1..d_1941:
    python src/run_cv.py baseline stats lgbm nn total --folds TEST
This script is the only place that reads the evaluation actuals for scoring.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import FC_DIR, H, OUT, ROOT, TAB_DIR, load_data, load_eval, load_fc
from evaluate import BENCHMARK, PRIMARY, score_folds

SUB_DIR = OUT / "submission"


def write_submission(ids: list[str], f: np.ndarray, name: str) -> None:
    df = pd.DataFrame(np.round(np.clip(f, 0, None), 4), columns=[f"F{k}" for k in range(1, H + 1)])
    df.insert(0, "id", ids)
    df.to_csv(SUB_DIR / name, index=False)


def main() -> None:
    info = json.loads((TAB_DIR / "selection.json").read_text(encoding="utf-8"))
    selected = info["selected"]
    data = load_data()
    actual = load_eval(data)
    scores = score_folds(data, ["TEST"], actuals={"TEST": actual})
    scores.drop(columns="fold").to_csv(TAB_DIR / "test_scores.csv", index=False)
    table = scores.set_index("model").sort_values(PRIMARY)
    cols = ["group", "wrmsse_2level", "wrmsse_item", "rmsse_total", "mean_rmsse", "mae", "bias_pct"]
    print(table[cols].round(4).to_string())
    print()
    for col in (PRIMARY, "wrmsse_item", "rmsse_total"):
        gain = 100 * (table[col][selected] / table[col][BENCHMARK] - 1)
        print(f"{col}: selected {selected} {table[col][selected]:.4f} vs {BENCHMARK} "
              f"{table[col][BENCHMARK]:.4f} ({gain:+.1f}%)")

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(ROOT / "sample_submission_afcs2026.csv")
    assert list(sample["id"]) == data.ids
    write_submission(data.ids, load_fc("TEST", selected), "forecast_evaluation_d1942_d1969.csv")
    if (FC_DIR / "F5" / f"{selected}.npy").exists():
        write_submission(data.ids, load_fc("F5", selected), "forecast_validation_d1914_d1941.csv")
    print("submission files written to", SUB_DIR)


if __name__ == "__main__":
    main()
