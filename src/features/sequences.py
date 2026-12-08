import numpy as np
import pandas as pd

from src.config import MAX_CONTEXT, PROCESSED_DIR
from src.evaluation.evaluate import load_features

CACHE = PROCESSED_DIR / "sequences.npz"

KNOWN_COVS = ["distance", "surface_awt", "venue_hv", "going_ord", "class_level", "draw_rel",
              "weight_carried", "log_rest_days", "jockey_win_rate", "trainer_win_rate"]
PAST_COVS = ["finish_pct", "early_pct"]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_rest_days"] = np.log1p(df.days_since_prev)
    train = df.split == "train"
    for c in KNOWN_COVS + PAST_COVS:
        mu, sd = df.loc[train, c].mean(), df.loc[train, c].std()
        df[c] = ((df[c] - mu) / (sd if sd > 0 else 1.0)).fillna(0.0)
    return df


def build_sequences(df: pd.DataFrame, max_context: int = MAX_CONTEXT) -> dict:
    d = _prepare(df)
    d = d.assign(_row=np.arange(len(d))).sort_values(["horse_code", "date", "race_id"])
    y = d.pi.to_numpy(np.float32)
    known = d[KNOWN_COVS].to_numpy(np.float32)
    past = d[PAST_COVS].to_numpy(np.float32)
    rows = d._row.to_numpy()
    horse_start = d.groupby("horse_code", sort=False).cumcount().to_numpy()  # position within horse

    targets = np.where(horse_start >= 1)[0]  # needs >= 1 previous start
    n, L, K, P = len(targets), max_context, len(KNOWN_COVS), len(PAST_COVS)
    ctx_y = np.full((n, L), np.nan, np.float32)
    ctx_known = np.zeros((n, K, L), np.float32)
    ctx_past = np.zeros((n, P, L), np.float32)
    length = np.zeros(n, np.int16)
    for j, t in enumerate(targets):
        k = min(horse_start[t], L)
        sl = slice(t - k, t)
        ctx_y[j, L - k:] = y[sl]
        ctx_known[j, :, L - k:] = known[sl].T
        ctx_past[j, :, L - k:] = past[sl].T
        length[j] = k
    return {"row": rows[targets], "ctx_y": ctx_y, "ctx_known": ctx_known, "ctx_past": ctx_past,
            "tgt_known": known[targets], "length": length}


def load_sequences(df: pd.DataFrame | None = None, rebuild: bool = False) -> dict:
    if CACHE.exists() and not rebuild:
        return dict(np.load(CACHE))
    seq = build_sequences(load_features() if df is None else df)
    np.savez_compressed(CACHE, **seq)
    return seq


if __name__ == "__main__":
    s = load_sequences(rebuild=True)
    print({k: v.shape for k, v in s.items()})
    print("mean context length:", float(s["length"].mean()))
