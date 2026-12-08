import itertools
import json

import numpy as np
import pandas as pd

from src.config import METRICS_DIR, PRED_DIR
from src.evaluation.evaluate import evaluate_model, load_features, print_results
from src.evaluation.metrics import race_metrics

ENSEMBLES = {
    "ens_lstm_chronos2ft": ["lstm_full", "chronos2_ft_full"],
    "ens_lstm_xgb": ["lstm_full", "xgb_full"],
    "ens_lstm_xgb_chronos2ft": ["lstm_full", "xgb_full", "chronos2_ft_full"],
}
GRID = np.round(np.arange(0, 1.0001, 0.1), 2)


def load_members(df, names):
    keys = df[["race_id", "horse_code"]]
    out = {}
    for n in names:
        p = pd.read_parquet(PRED_DIR / f"{n}.parquet")[["race_id", "horse_code", "pred_pi"]]
        out[n] = keys.merge(p, on=["race_id", "horse_code"], how="left").pred_pi.to_numpy()
    return out


def weight_sets(k):
    for w in itertools.product(GRID, repeat=k):
        if abs(sum(w) - 1) < 1e-9:
            yield np.array(w)


def main():
    df = load_features()
    val = df[df.split == "val"]
    results, chosen = [], {}
    for name, members in ENSEMBLES.items():
        missing = [m for m in members if not (PRED_DIR / f"{m}.parquet").exists()]
        if missing:
            print(f"[skip] {name}: no predictions for {missing}")
            continue
        preds = load_members(df, members)
        if any(np.isnan(preds[m][val.index]).all() for m in members):
            print(f"[skip] {name}: a member has no validation forecasts")
            continue
        best = None
        for w in weight_sets(len(members)):
            combo = sum(wi * preds[m] for wi, m in zip(w, members))
            score = race_metrics(val.assign(ens=combo[val.index]), "ens")["spearman"]  # weights chosen on val
            if best is None or score > best[0]:
                best = (score, w)
        w = best[1]
        combo = pd.Series(sum(wi * preds[m] for wi, m in zip(w, members)), index=df.index)
        weights = {m: float(wi) for m, wi in zip(members, w)}
        chosen[name] = {"weights": weights, "val_spearman": round(best[0], 4)}
        print(f"{name}: weights {weights} (val Spearman {best[0]:.3f})")
        results.append(evaluate_model(name, df, combo, family="ensemble",
                                      notes="weighted average of PI forecasts, weights chosen on validation: "
                                            + ", ".join(f"{m} {wi:.1f}" for m, wi in weights.items())))
    (METRICS_DIR / "ensemble_weights.json").write_text(json.dumps(chosen, indent=2))
    if results:
        print_results(pd.concat(results))


if __name__ == "__main__":
    main()
