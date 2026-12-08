import argparse

import numpy as np
import pandas as pd

from src.config import METRICS_DIR, PRED_DIR, RANDOM_SEED
from src.evaluation.evaluate import load_features

N_BOOT = 2000


def per_race(df_test: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    d = df_test.merge(pred, on=["race_id", "horse_code"], how="left")
    d["pos"] = d.finish_pos.fillna(d.field_size + 1)
    d["tiebreak"] = rng.random(len(d))
    d = d.sort_values(["race_id", "pred_pi", "tiebreak"], ascending=[True, False, True])
    rows = []
    for rid, r in d.groupby("race_id", sort=True):
        pos = r.pos.to_numpy()
        n = len(pos)
        sp = np.corrcoef(np.arange(n), pd.Series(pos).rank().to_numpy())[0, 1] if n > 2 else np.nan
        rows.append((rid, float(pos[0] == 1), sp))
    return pd.DataFrame(rows, columns=["race_id", "winner_hit", "spearman"]).set_index("race_id")


def main(ref: str) -> None:
    df = load_features()
    test = df[df.split == "test"][["race_id", "horse_code", "finish_pos", "field_size"]]
    races = np.sort(test.race_id.unique())
    per_model = {}
    for f in sorted(PRED_DIR.glob("*.parquet")):
        p = pd.read_parquet(f)
        p = p[p.split == "test"][["race_id", "horse_code", "pred_pi"]]
        if p.empty:
            continue
        per_model[f.stem] = per_race(test, p).reindex(races)

    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.integers(0, len(races), size=(N_BOOT, len(races)))
    ref_tab = per_model.get(ref)
    out = []
    for name, tab in per_model.items():
        row = {"model": name}
        for m in ["winner_hit", "spearman"]:
            v = tab[m].to_numpy()
            boots = np.nanmean(v[idx], axis=1)
            row[m] = np.nanmean(v)
            row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(boots, [2.5, 97.5])
            if ref_tab is not None and name != ref:
                diff = np.nanmean(v[idx], axis=1) - np.nanmean(ref_tab[m].to_numpy()[idx], axis=1)
                row[f"{m}_p_better_than_ref"] = float((diff > 0).mean())
        out.append(row)
    res = pd.DataFrame(out).sort_values("spearman", ascending=False)
    res.to_csv(METRICS_DIR / "bootstrap_ci.csv", index=False)
    print(f"reference for paired comparison: {ref}")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="xgb_full")
    main(ap.parse_args().ref)
