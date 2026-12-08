import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DB_PATH, METRICS_DIR, RAW_ZIP

SCHEMA = Path(__file__).with_name("schema.sql")

VENUES = {"Sha Tin": "ST", "Happy Valley": "HV"}

CLASS_LEVEL = {
    "Griffin Race": 0.0,  # debutant griffins, unrated
    "Class 5": 1.0,
    "Class 4": 2.0, "Class 4 (Restricted)": 2.0,
    "Class 3": 3.0, "Class 3 (Restricted)": 3.0,
    "Class 2": 4.0,
    "Class 1": 5.0,
    "4 Year Olds": 5.5,  # 4YO Classic series
    "Group Three": 6.0,
    "Group Two": 7.0,
    "Group One": 8.0,
}

WITHDRAWN = {"WV", "WV-A", "WX", "WX-A", "WXNR"}  # never started
NON_FINISH = {"PU", "UR", "FE", "DNF", "TNP", "DISQ"}  # started, no valid time


def season_of(date: pd.Series) -> pd.Series:
    start = np.where(date.dt.month >= 9, date.dt.year, date.dt.year - 1)
    return pd.Series([f"{s}/{str(s + 1)[2:]}" for s in start], index=date.index)


def load_raw() -> pd.DataFrame:
    with zipfile.ZipFile(RAW_ZIP) as zf:
        frames = [pd.read_csv(zf.open(n), dtype=str) for n in sorted(zf.namelist())]
    return pd.concat(frames, ignore_index=True)


def parse_course(course: pd.Series):
    surface = np.where(course.str.contains("ALL WEATHER", case=False), "AWT", "TURF")
    rail = course.str.extract(r'"([A-C](?:\+\d)?)"', expand=False)
    return surface, rail


def fix_duplicate_race_numbers(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    key = ["race_date", "track", "race_number"]
    race_sig = ["race_class", "distance", "course_type"]
    sigs = df.drop_duplicates(key + race_sig)[key + race_sig]
    clashes = sigs[sigs.duplicated(key, keep=False)]
    fixed = []
    for (date, track, no), grp in clashes.groupby(key):
        grp = grp.assign(lvl=grp.race_class.map(CLASS_LEVEL)).sort_values("lvl")
        next_no = df.loc[(df.race_date == date) & (df.track == track), "race_number"].max()
        for _, row in grp.iloc[1:].iterrows():
            next_no += 1
            m = ((df.race_date == date) & (df.track == track) & (df.race_number == no)
                 & (df.race_class == row.race_class) & (df.distance == row.distance)
                 & (df.course_type == row.course_type))
            df.loc[m, "race_number"] = next_no
            fixed.append(f"{date} {track} race {no} ({row.race_class} {row.distance}m) -> race {next_no}")
    log["renumbered_races"] = fixed
    return df


def main() -> None:
    log: dict = {}
    df = load_raw()
    log["raw_rows"] = len(df)

    df["race_number"] = df.race_number.astype(int)
    df["distance"] = df.distance.astype(int)
    for c in ["finishing_time", "weight_carried", "horse_weight", "win_odds",
              "sec1_time", "sec2_time", "sec3_time", "sec4_time", "sec5_time", "sec6_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["barrier_draw"] = pd.to_numeric(df.barrier_draw, errors="coerce")
    df["finishing_time"] = df.finishing_time.round(2)  # float noise like 106.72999

    unknown_class = sorted(set(df.race_class) - set(CLASS_LEVEL))
    if unknown_class:
        raise ValueError(f"Unknown race classes: {unknown_class}")

    df = fix_duplicate_race_numbers(df, log)

    fp = df.finish_position.str.strip()
    code = fp.str.replace(r"^\d+\s*", "", regex=True)
    df["dead_heat"] = (code == "DH").astype(int)
    df["finish_pos"] = pd.to_numeric(fp.str.extract(r"^(\d+)", expand=False), errors="coerce")
    df["status"] = np.where(code.isin(NON_FINISH), code, "FIN")
    withdrawn = code.isin(WITHDRAWN)
    log["dropped_withdrawn"] = int(withdrawn.sum())
    df = df[~withdrawn].copy()
    df.loc[df.status != "FIN", ["finish_pos", "finishing_time"]] = np.nan
    log["non_finishers"] = df.status.value_counts().drop("FIN", errors="ignore").to_dict()

    no_time = (df.status == "FIN") & df.finishing_time.isna()
    log["finishers_without_time"] = int(no_time.sum())

    df["date"] = pd.to_datetime(df.race_date, format="%Y/%m/%d")
    df["venue"] = df.track.map(VENUES)
    df["surface"], df["rail"] = parse_course(df.course_type)
    df["going"] = df.track_condition.str.upper().str.strip()
    df["class_level"] = df.race_class.map(CLASS_LEVEL)
    df["early_pos"] = pd.to_numeric(df.running_position.str.split().str[0], errors="coerce")
    df["date_s"] = df.date.dt.strftime("%Y-%m-%d")
    df["meeting_id"] = df.date_s + "_" + df.venue
    df["race_id"] = df.meeting_id + "_" + df.race_number.map("{:02d}".format)

    dup = df.duplicated(["race_id", "horse_code"])
    log["dropped_duplicate_runs"] = int(dup.sum())
    df = df[~dup]

    races = (df.groupby("race_id")
               .agg(meeting_id=("meeting_id", "first"), date=("date_s", "first"),
                    venue=("venue", "first"), race_no=("race_number", "first"),
                    race_class=("race_class", "first"), class_level=("class_level", "first"),
                    distance=("distance", "first"), surface=("surface", "first"),
                    rail=("rail", "first"), going=("going", "first"),
                    field_size=("horse_code", "size"), winner_time=("finishing_time", "min"))
               .reset_index())

    meetings = (races.groupby("meeting_id")
                  .agg(date=("date", "first"), venue=("venue", "first"), n_races=("race_id", "size"))
                  .reset_index())
    meetings["season"] = season_of(pd.to_datetime(meetings.date)).values
    meetings = meetings[["meeting_id", "date", "venue", "season", "n_races"]]

    horses = (df.sort_values("date")
                .groupby("horse_code")
                .agg(horse_name=("horse_name", "last"), first_run=("date_s", "first"),
                     last_run=("date_s", "last"), n_runs=("race_id", "size"))
                .reset_index())

    runs = df.rename(columns={"barrier_draw": "draw", "finishing_time": "finish_time",
                              "running_position": "running_pos",
                              **{f"sec{i}_time": f"sec{i}" for i in range(1, 7)}})
    runs = runs[["race_id", "horse_code", "jockey", "trainer", "draw", "weight_carried",
                 "horse_weight", "win_odds", "status", "finish_pos", "dead_heat",
                 "finish_time", "running_pos", "early_pos",
                 "sec1", "sec2", "sec3", "sec4", "sec5", "sec6"]]

    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as con:
        con.executescript(SCHEMA.read_text())
        for name, table in [("meetings", meetings), ("races", races),
                            ("horses", horses), ("runs", runs)]:
            table.to_sql(name, con, if_exists="append", index=False)
        con.execute("VACUUM")

    log.update(meetings=len(meetings), races=len(races), horses=len(horses), runs=len(runs),
               date_range=[meetings.date.min(), meetings.date.max()],
               seasons=meetings.season.value_counts().sort_index().to_dict())
    (METRICS_DIR / "data_cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "renumbered_races"}, indent=2))
    print(f"\nDatabase written to {DB_PATH} ({DB_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
