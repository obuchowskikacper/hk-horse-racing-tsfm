import json
import sqlite3

import numpy as np
import pandas as pd
from src.config import DB_PATH, METRICS_DIR, MIN_HISTORY, PROCESSED_DIR, TRAIN_END, VAL_END

OUT = PROCESSED_DIR / "runs_features.parquet"

GOING_ORD = {
    "FAST": 0, "GOOD TO FIRM": 1, "WET FAST": 1, "GOOD": 2, "GOOD TO YIELDING": 3,
    "SEALED": 3, "WET SLOW": 4, "YIELDING": 4, "YIELDING TO SOFT": 5, "SOFT": 5, "HEAVY": 6,
}
RAIL_ORD = {"A": 0, "A+3": 1, "B": 2, "B+2": 3, "C": 4, "C+3": 5}

RACE_FEATURES = [
    "distance", "surface_awt", "venue_hv", "going_ord", "rail_ord", "class_level",
    "field_size", "draw", "draw_rel", "weight_carried", "weight_rel", "horse_weight",
    "horse_weight_change", "days_since_prev", "month", "class_change", "dist_change",
    "jockey_win_rate", "jockey_place_rate", "jockey_rides",
    "trainer_win_rate", "trainer_place_rate",
]
HISTORY_FEATURES = [
    "n_prev_runs", "pi_lag1", "pi_lag2", "pi_lag3", "pi_lag4", "pi_lag5",
    "pi_mean3", "pi_mean5", "pi_ewm", "pi_mean_all", "pi_std5", "pi_max5",
    "pi_mean_same_surface", "pi_mean_same_dist",
    "prev_finish_pct", "prev_early_pct", "early_pct_mean3",
]
TARGET = "pi"


def load_runs() -> pd.DataFrame:
    q = """
        SELECT r.*, ra.date, ra.venue, ra.race_no, ra.race_class, ra.class_level,
               ra.distance, ra.surface, ra.rail, ra.going, ra.field_size, ra.winner_time
        FROM runs r JOIN races ra USING (race_id)
    """
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql(q, con)
    df["date"] = pd.to_datetime(df.date)
    return df.sort_values(["horse_code", "date", "race_id"]).reset_index(drop=True)


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    df["split"] = np.select(
        [df.date <= TRAIN_END, df.date <= VAL_END], ["train", "val"], default="test")
    return df


def fit_performance_index(df: pd.DataFrame):
    from sklearn.compose import ColumnTransformer  # local import: the app does not need sklearn
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import OneHotEncoder
    df["speed"] = df.distance / df.finish_time  # m/s
    df["course_key"] = df.venue + "|" + df.surface + "|" + df.distance.astype(str)
    cols = ["course_key", "going"]
    fit_rows = (df.split == "train") & df.speed.notna()  # par model fitted on train only
    model = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cols)])
    X = model.fit_transform(df.loc[fit_rows, cols])
    lr = LinearRegression().fit(X, df.loc[fit_rows, "speed"])
    df["par_speed"] = lr.predict(model.transform(df[cols]))  # expected speed for course x distance x going
    resid_sd = float((df.loc[fit_rows, "speed"] - df.loc[fit_rows, "par_speed"]).std())
    df["pi"] = ((df.speed - df.par_speed) / resid_sd).clip(-6, 6)  # performance index: 0 = par, +1 = 1 SD faster

    names = model.get_feature_names_out()
    coefs = dict(zip(names, lr.coef_))
    par = (df[fit_rows].groupby("course_key").par_speed.mean().round(3).to_dict())
    going_eff = {k.split("__")[-1].replace("going_", ""): round(v, 4)
                 for k, v in coefs.items() if "going_" in k}
    info = {"fit_period": f"<= {TRAIN_END}", "n_fit_runs": int(fit_rows.sum()),
            "resid_sd_mps": round(resid_sd, 4), "r2_train": round(float(lr.score(X, df.loc[fit_rows, 'speed'])), 4),
            "par_speed_mps_by_course": par, "going_effect_mps": going_eff}
    return df, info


def _pct(pos, field):
    return (pos - 1) / (field - 1).clip(lower=1)


def add_race_features(df: pd.DataFrame) -> pd.DataFrame:
    df["surface_awt"] = (df.surface == "AWT").astype(int)
    df["venue_hv"] = (df.venue == "HV").astype(int)
    df["going_ord"] = df.going.map(GOING_ORD)
    df["rail_ord"] = df.rail.map(RAIL_ORD)  # NaN on all-weather track
    df["month"] = df.date.dt.month
    df["draw_rel"] = _pct(df.draw, df.field_size)
    df["weight_rel"] = df.weight_carried - df.groupby("race_id").weight_carried.transform("mean")
    df["finish_pct"] = _pct(df.finish_pos, df.field_size)
    df["early_pct"] = _pct(df.early_pos, df.field_size)
    df["won"] = (df.finish_pos == 1).astype(int)
    df["placed"] = (df.finish_pos <= 3).astype(int)
    return df


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("horse_code", sort=False)
    prev_pi = g.pi.shift(1)  # PI of previous start
    df["n_prev_runs"] = g.cumcount()
    df["n_prev_valid"] = prev_pi.notna().groupby(df.horse_code).cumsum()
    for k in range(1, 6):
        df[f"pi_lag{k}"] = g.pi.shift(k)
    gp = prev_pi.groupby(df.horse_code)
    df["pi_mean3"] = gp.transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["pi_mean5"] = gp.transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["pi_std5"] = gp.transform(lambda s: s.rolling(5, min_periods=2).std())
    df["pi_max5"] = gp.transform(lambda s: s.rolling(5, min_periods=1).max())
    df["pi_ewm"] = gp.transform(lambda s: s.ewm(alpha=0.3, ignore_na=True).mean())  # smoothed recent form
    df["pi_mean_all"] = gp.transform(lambda s: s.expanding().mean())

    for key, name in [("surface", "pi_mean_same_surface"), ("distance", "pi_mean_same_dist")]:
        df[name] = (df.groupby(["horse_code", key], sort=False).pi
                      .transform(lambda s: s.shift(1).expanding().mean()))

    df["days_since_prev"] = g.date.diff().dt.days
    df["class_change"] = df.class_level - g.class_level.shift(1)
    df["dist_change"] = df.distance - g.distance.shift(1)
    df["horse_weight_change"] = df.horse_weight - g.horse_weight.shift(1)
    df["prev_finish_pct"] = g.finish_pct.shift(1)
    df["prev_early_pct"] = g.early_pct.shift(1)
    df["early_pct_mean3"] = (g.early_pct.shift(1).groupby(df.horse_code)
                               .transform(lambda s: s.rolling(3, min_periods=1).mean()))
    return df


def add_connection_form(df: pd.DataFrame, who: str, k: float = 30.0) -> pd.DataFrame:
    daily = (df.groupby([who, "date"]).agg(rides=("won", "size"), wins=("won", "sum"),
                                           places=("placed", "sum"))
               .reset_index().sort_values([who, "date"]))
    cum = daily.groupby(who)[["rides", "wins", "places"]].cumsum() - daily[["rides", "wins", "places"]]
    p_win = df.won.mean()
    p_place = df.placed.mean()
    daily[f"{who}_win_rate"] = (cum.wins + k * p_win) / (cum.rides + k)
    daily[f"{who}_place_rate"] = (cum.places + k * p_place) / (cum.rides + k)
    daily[f"{who}_rides"] = cum.rides
    keep = [who, "date", f"{who}_win_rate", f"{who}_place_rate", f"{who}_rides"]
    return df.merge(daily[keep], on=[who, "date"], how="left")


def add_prior(df: pd.DataFrame) -> pd.DataFrame:
    debut = df[(df.split == "train") & (df.n_prev_valid == 0) & df.pi.notna()]
    by_class = debut.groupby("class_level").pi.mean()
    df["pi_prior"] = df.class_level.map(by_class).fillna(debut.pi.mean())
    df["has_history"] = (df.n_prev_valid >= MIN_HISTORY).astype(int)
    return df


def main() -> None:
    df = add_split(load_runs())
    df, pi_info = fit_performance_index(df)
    df = add_race_features(df)
    df = add_history_features(df)
    df = add_connection_form(df, "jockey")
    df = add_connection_form(df, "trainer")
    df = add_prior(df)
    df = df.sort_values(["date", "race_id", "horse_code"]).reset_index(drop=True)

    keep = (["race_id", "date", "split", "horse_code", "jockey", "trainer", "venue", "surface",
             "going", "race_class", "status", "finish_pos", "won", "placed", "win_odds",
             "finish_time", "speed", "par_speed", "pi", "pi_prior", "has_history",
             "n_prev_valid", "finish_pct", "early_pct"]
            + RACE_FEATURES + HISTORY_FEATURES)
    keep = list(dict.fromkeys(keep))  # drop duplicates, keep order
    df[keep].to_parquet(OUT, index=False)
    (METRICS_DIR / "performance_index.json").write_text(json.dumps(pi_info, indent=2))

    summary = df.groupby("split").agg(runs=("race_id", "size"), races=("race_id", "nunique"),
                                      with_history=("has_history", "mean"),
                                      date_min=("date", "min"), date_max=("date", "max"))
    print(summary.to_string())
    print(f"\nPI fit: R2(train)={pi_info['r2_train']}, resid SD={pi_info['resid_sd_mps']} m/s")
    print(f"Saved {OUT} ({len(df)} rows, {len(keep)} columns)")


if __name__ == "__main__":
    main()
