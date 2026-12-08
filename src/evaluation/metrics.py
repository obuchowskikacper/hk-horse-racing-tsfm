import numpy as np
import pandas as pd

from src.config import RANDOM_SEED


def point_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    e = y_pred[m] - y_true[m]
    return {
        "n": int(m.sum()),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "pearson": float(np.corrcoef(y_true[m], y_pred[m])[0, 1]),
    }


def _dcg(rel):
    return float(np.sum(rel / np.log2(np.arange(2, len(rel) + 2))))


def race_metrics(df: pd.DataFrame, score_col: str) -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    d = df[["race_id", "finish_pos", "field_size", score_col]].copy()
    d["pos"] = d.finish_pos.fillna(d.field_size + 1)
    d["tiebreak"] = rng.random(len(d))
    d = d.sort_values(["race_id", score_col, "tiebreak"], ascending=[True, False, True])

    out = {"winner_hit": [], "top3_hit": [], "top3_overlap": [], "spearman": [],
           "ndcg3": [], "random_winner": []}
    for _, r in d.groupby("race_id", sort=False):
        pos = r.pos.to_numpy()
        n = len(pos)
        out["winner_hit"].append(pos[0] == 1)
        out["top3_hit"].append(pos[0] <= 3)
        out["top3_overlap"].append(np.sum(pos[:3] <= 3) / 3)
        pred_rank = np.arange(1, n + 1)
        true_rank = pd.Series(pos).rank().to_numpy()
        out["spearman"].append(np.corrcoef(pred_rank, true_rank)[0, 1] if n > 2 else np.nan)
        rel = np.clip(4 - pos, 0, None)
        ideal = np.sort(rel)[::-1][:3]
        out["ndcg3"].append(_dcg(rel[:3]) / _dcg(ideal) if ideal.sum() > 0 else np.nan)
        out["random_winner"].append(np.sum(pos == 1) / n)
    res = {k: float(np.nanmean(v)) for k, v in out.items()}
    res["races"] = int(d.race_id.nunique())
    return res
