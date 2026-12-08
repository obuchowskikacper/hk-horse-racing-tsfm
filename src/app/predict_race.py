import argparse
import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd

from src.app.numpy_lstm import NumpyLSTM, make_inputs_np
from src.config import DB_PATH, RANDOM_SEED, RESULTS_DIR
from src.data.build_database import CLASS_LEVEL
from src.evaluation.evaluate import load_features
from src.features.build_dataset import GOING_ORD
from src.features.sequences import KNOWN_COVS, PAST_COVS, _prepare

MODEL = "lstm_full"
L = 32
N_SIM = 20000
OUT_DIR = RESULTS_DIR / "app"


@lru_cache(maxsize=1)
def context():
    df = load_features()
    with sqlite3.connect(DB_PATH) as con:
        names = pd.read_sql("SELECT horse_code, horse_name FROM horses", con)
    p = pd.read_parquet(RESULTS_DIR / "predictions" / f"{MODEL}.parquet")
    v = df[df.split == "val"][["race_id", "horse_code", "pi"]].merge(p, on=["race_id", "horse_code"]).dropna()
    prior = df[(df.split == "train") & (df.n_prev_valid == 0)].groupby("class_level").pi.mean()
    return {"df": df, "names": names, "model": NumpyLSTM(), "sigma": float((v.pi - v.pred_pi).std()),
            "prior": prior}


def connection_rate(df, who, name, date, k=30.0):
    past = df[(df[who] == name) & (df.date < date)]
    return (past.won.sum() + k * df.won.mean()) / (len(past) + k)


def resolve_horses(names_tab, horses):
    by_code = set(names_tab.horse_code)
    by_name = dict(zip(names_tab.horse_name.str.upper(), names_tab.horse_code))
    return [h if h in by_code else by_name.get(str(h).strip().upper(), str(h).strip()) for h in horses]


def new_race_rows(df, names_tab, date, venue, distance, surface, going, race_class, runners):
    date = pd.Timestamp(date)
    codes = resolve_horses(names_tab, runners.horse)
    field = len(runners)
    rows = []
    for code, (_, x) in zip(codes, runners.iterrows()):
        prev = df[(df.horse_code == code) & (df.date < date)]
        rows.append({
            "race_id": f"NEW_{date.date()}_{venue}", "date": date, "split": "new", "horse_code": code,
            "jockey": x.jockey, "trainer": x.trainer, "draw": int(x.draw), "weight_carried": float(x.weight),
            "distance": int(distance), "surface_awt": int(surface.upper() == "AWT"),
            "venue_hv": int(venue.upper() == "HV"), "going_ord": GOING_ORD[going.upper()],
            "class_level": CLASS_LEVEL[race_class], "field_size": field,
            "draw_rel": (x.draw - 1) / max(field - 1, 1),
            "days_since_prev": (date - prev.date.max()).days if len(prev) else np.nan,
            "jockey_win_rate": connection_rate(df, "jockey", x.jockey, date),
            "trainer_win_rate": connection_rate(df, "trainer", x.trainer, date),
            "finish_pct": np.nan, "early_pct": np.nan, "pi": np.nan, "finish_pos": np.nan,
        })
    return pd.DataFrame(rows)


def build_context(d, race):
    n, K, P = len(race), len(KNOWN_COVS), len(PAST_COVS)
    seq = {"ctx_y": np.full((n, L), np.nan, np.float32), "ctx_known": np.zeros((n, K, L), np.float32),
           "ctx_past": np.zeros((n, P, L), np.float32), "length": np.zeros(n, np.int16),
           "tgt_known": race[KNOWN_COVS].to_numpy(np.float32)}
    date = race.date.iloc[0]
    for j, code in enumerate(race.horse_code):
        h = d[(d.horse_code == code) & (d.date < date)].sort_values(["date", "race_id"]).tail(L)  # last 32 starts before the race
        k = len(h)
        seq["length"][j] = k
        if k:
            seq["ctx_y"][j, L - k:] = h.pi.to_numpy(np.float32)
            seq["ctx_known"][j, :, L - k:] = h[KNOWN_COVS].to_numpy(np.float32).T
            seq["ctx_past"][j, :, L - k:] = h[PAST_COVS].to_numpy(np.float32).T
    return seq


def _forecast(ctx, d, race, raw, class_levels):
    seq = build_context(d, race)
    pred = ctx["model"](*make_inputs_np(seq, True))  # LSTM forecast of each PI
    has_hist = (~np.isnan(seq["ctx_y"])).any(axis=1)
    prior = ctx["prior"]
    pred = np.where(has_hist, pred, [prior.get(v, prior.mean()) for v in class_levels])  # debutants: class average
    rng = np.random.default_rng(RANDOM_SEED)
    sims = pred[None, :] + rng.normal(0, ctx["sigma"], size=(N_SIM, len(pred)))  # 20,000 simulated races
    order = np.argsort(-sims, axis=1)
    p_win = np.bincount(order[:, 0], minlength=len(pred)) / N_SIM  # share of simulations won
    p_top3 = np.bincount(order[:, :3].ravel(), minlength=len(pred)) / N_SIM
    names = dict(ctx["names"].values)
    return pd.DataFrame({
        "horse": [names.get(c, c) for c in raw.horse_code], "code": raw.horse_code.values,
        "draw": raw.draw.values.astype(int), "jockey": raw.jockey.values,
        "starts_in_db": seq["length"], "pred_PI": pred.round(3),
        "P(win)": p_win.round(3), "P(top3)": p_top3.round(3)})


def _rank(out):
    out = out.sort_values("pred_PI", ascending=False).reset_index(drop=True)
    out.index += 1
    return out


def predict_replay(race_id):
    ctx = context()
    df = ctx["df"]
    raw = df[df.race_id == race_id]
    if raw.empty:
        raise ValueError(f"race {race_id} not in the database")
    d = _prepare(df)
    out = _forecast(ctx, d, d.loc[raw.index], raw, raw.class_level.to_numpy())
    out["actual_pos"] = raw.finish_pos.values
    return _rank(out)


def predict_new(date, venue, distance, surface, going, race_class, runners: pd.DataFrame):
    ctx = context()
    df = ctx["df"]
    raw = new_race_rows(df, ctx["names"], date, venue, distance, surface, going, race_class, runners)
    d = _prepare(pd.concat([df, raw], ignore_index=True))
    race = d[d.split == "new"]
    return _rank(_forecast(ctx, d, race, raw, np.array([CLASS_LEVEL[race_class]] * len(raw))))


def main(a):
    if a.race_id:
        out = predict_replay(a.race_id)
        info = a.race_id
    else:
        out = predict_new(a.date, a.venue, a.distance, a.surface, a.going, a.race_class, pd.read_csv(a.runners))
        info = f"{a.date} {a.venue} {a.race_class} {a.distance}m {a.surface} {a.going}"
    print(f"\nRace: {info}   model: {MODEL}   simulated {N_SIM} times (error SD {context()['sigma']:.2f})\n")
    print(out.to_string())
    if a.race_id:
        pos = out.actual_pos.fillna(len(out) + 1)
        sp = np.corrcoef(np.arange(len(out)), pos.rank())[0, 1]
        print(f"\nPredicted #1 finished: {int(pos.iloc[0]) if pos.iloc[0] <= len(out) else 'DNF'}"
              f"   |   Spearman(predicted, actual order) = {sp:.2f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"prediction_{(a.race_id or str(a.date) + '_' + a.venue)}.csv"
    out.to_csv(path)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predict the finishing order of a Hong Kong race")
    ap.add_argument("--race-id", help="replay a race from the database, e.g. 2026-07-12_ST_05")
    ap.add_argument("--date")
    ap.add_argument("--venue", choices=["ST", "HV"])
    ap.add_argument("--distance", type=int)
    ap.add_argument("--surface", choices=["TURF", "AWT"])
    ap.add_argument("--going", default="GOOD")
    ap.add_argument("--race-class", default="Class 4")
    ap.add_argument("--runners", help="CSV with columns horse,draw,weight,jockey,trainer")
    main(ap.parse_args())
