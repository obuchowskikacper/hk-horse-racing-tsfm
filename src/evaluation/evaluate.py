import json

import pandas as pd

from src.config import METRICS_DIR, PRED_DIR, PROCESSED_DIR
from src.evaluation.metrics import point_metrics, race_metrics

FEATURES_PATH = PROCESSED_DIR / "runs_features.parquet"
LEADERBOARD = METRICS_DIR / "leaderboard.csv"


def load_features() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PATH)


def evaluate_model(name: str, df: pd.DataFrame, pred_pi: pd.Series, family: str,
                   splits=("val", "test"), notes: str = "", point: bool = True,
                   record: bool = True) -> pd.DataFrame:
    d = df.loc[df.split.isin(splits)].copy()
    d["pred_model"] = pred_pi.reindex(d.index)
    use_model = (d.has_history == 1) & d.pred_model.notna()
    d["pred_pi"] = d.pred_model.where(use_model, d.pi_prior)

    rows = []
    for split in splits:
        s = d[d.split == split]
        hist = s[(s.has_history == 1) & s.pi.notna()]
        pm = point_metrics(hist.pi, hist.pred_pi)
        if not point:  # score is not on the PI scale (e.g. betting odds)
            pm.update(mae=float("nan"), rmse=float("nan"), pearson=float("nan"))
        rm = race_metrics(s, "pred_pi")
        rows.append({"model": name, "family": family, "split": split,
                     "mae": pm["mae"], "rmse": pm["rmse"], "pearson": pm["pearson"],
                     "n_forecasts": pm["n"], **{k: v for k, v in rm.items()},
                     "coverage": float(use_model[s.index].mean()), "notes": notes})
    res = pd.DataFrame(rows)
    if not record:
        return res

    d[["race_id", "horse_code", "split", "pred_pi"]].to_parquet(PRED_DIR / f"{name}.parquet", index=False)
    if LEADERBOARD.exists():
        lb = pd.read_csv(LEADERBOARD)
        lb = lb[lb.model != name]
        lb = pd.concat([lb, res], ignore_index=True)
    else:
        lb = res
    lb.sort_values(["split", "winner_hit"], ascending=[True, False]).to_csv(LEADERBOARD, index=False)
    return res


def print_results(res: pd.DataFrame) -> None:
    cols = ["model", "split", "mae", "rmse", "pearson", "winner_hit", "top3_hit",
            "top3_overlap", "spearman", "ndcg3", "races"]
    print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


SWEEP_LOG = METRICS_DIR / "finetune_sweeps.csv"


def log_sweep(row: dict) -> None:
    new = pd.DataFrame([row])
    if SWEEP_LOG.exists():
        old = pd.read_csv(SWEEP_LOG)
        new = pd.concat([old[old.run != row["run"]], new], ignore_index=True)
    new.to_csv(SWEEP_LOG, index=False)


SWEEP_PRED_DIR = PRED_DIR / "sweeps"


def save_sweep_predictions(run: str, pred: pd.Series) -> None:
    SWEEP_PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred.dropna().rename("pred").to_frame().to_parquet(SWEEP_PRED_DIR / f"{run}.parquet")


def promote_sweep_run(run: str, name: str, df: pd.DataFrame, family: str = "fine-tuned", notes: str = ""):
    p = pd.read_parquet(SWEEP_PRED_DIR / f"{run}.parquet")["pred"]
    return evaluate_model(name, df, p.reindex(df.index), family=family, splits=("test",), notes=notes)


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=float))
