import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import METRICS_DIR, RANDOM_SEED
from src.evaluation.evaluate import load_features
from src.evaluation.metrics import point_metrics, race_metrics
from src.features.build_dataset import HISTORY_FEATURES, RACE_FEATURES


def add_long_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["horse_code", "date", "race_id"])
    g = df.groupby("horse_code").pi
    for k in range(6, 11):
        df[f"pi_lag{k}"] = g.shift(k)
    prev = g.shift(1).groupby(df.horse_code)
    df["pi_mean10"] = prev.transform(lambda s: s.rolling(10, min_periods=1).mean())
    df["pi_mean20"] = prev.transform(lambda s: s.rolling(20, min_periods=1).mean())
    return df.sort_index()


def run(df, feats, depth):
    rows = (df.has_history == 1) & df.pi.notna()
    tr, va = df[rows & (df.split == "train")], df[rows & (df.split == "val")]
    model = xgb.XGBRegressor(
        n_estimators=3000, learning_rate=0.03, max_depth=depth, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.8, eval_metric="mae", early_stopping_rounds=100,
        random_state=RANDOM_SEED, n_jobs=-1)
    model.fit(tr[feats], tr.pi, eval_set=[(va[feats], va.pi)], verbose=False)
    d = df[df.split.isin(["val", "test"])].copy()
    d["pred"] = np.where(d.has_history == 1, model.predict(d[feats]), d.pi_prior)
    out = {}
    for split in ["val", "test"]:
        s = d[d.split == split]
        h = s[(s.has_history == 1) & s.pi.notna()]
        r = race_metrics(s, "pred")
        out.update({f"{split}_mae": point_metrics(h.pi, h.pred)["mae"],
                    f"{split}_winner_hit": r["winner_hit"], f"{split}_spearman": r["spearman"]})
    return out


def main() -> None:
    df = add_long_history(load_features())
    base = HISTORY_FEATURES + RACE_FEATURES
    longer = base + [f"pi_lag{k}" for k in range(6, 11)] + ["pi_mean10", "pi_mean20"]
    variants = [("baseline (depth 3, 5 lags)", base, 3),
                ("depth 9", base, 9),
                ("depth 12", base, 12),
                ("long history (depth 3, 10 lags + mean10/20)", longer, 3)]
    rows = []
    for name, feats, depth in variants:
        print(f"running: {name}")
        rows.append({"variant": name, "max_depth": depth, "n_features": len(feats), **run(df, feats, depth)})
    res = pd.DataFrame(rows)
    res.to_csv(METRICS_DIR / "xgb_depth_vs_history.csv", index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
