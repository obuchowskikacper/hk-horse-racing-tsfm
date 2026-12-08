-- Hong Kong racing database (SQLite). One row per entity, normalised.

DROP TABLE IF EXISTS runs;
DROP TABLE IF EXISTS races;
DROP TABLE IF EXISTS horses;
DROP TABLE IF EXISTS meetings;

CREATE TABLE meetings (
    meeting_id   TEXT PRIMARY KEY,          -- e.g. 2026-07-12_ST
    date         TEXT NOT NULL,             -- ISO yyyy-mm-dd
    venue        TEXT NOT NULL,             -- ST = Sha Tin, HV = Happy Valley
    season       TEXT NOT NULL,             -- e.g. 2025/26 (Sep -> Jul)
    n_races      INTEGER NOT NULL
);

CREATE TABLE races (
    race_id      TEXT PRIMARY KEY,          -- e.g. 2026-07-12_ST_01
    meeting_id   TEXT NOT NULL REFERENCES meetings(meeting_id),
    date         TEXT NOT NULL,
    venue        TEXT NOT NULL,
    race_no      INTEGER NOT NULL,
    race_class   TEXT NOT NULL,             -- raw label, e.g. "Class 4", "Group One"
    class_level  REAL NOT NULL,             -- ordinal, higher = stronger race
    distance     INTEGER NOT NULL,          -- metres
    surface      TEXT NOT NULL,             -- TURF / AWT
    rail         TEXT,                      -- A, A+3, B, B+2, C, C+3 (turf only)
    going        TEXT NOT NULL,             -- GOOD, GOOD TO FIRM, ...
    field_size   INTEGER NOT NULL,          -- declared starters (withdrawals excluded)
    winner_time  REAL                       -- seconds
);

CREATE TABLE horses (
    horse_code   TEXT PRIMARY KEY,          -- HKJC brand code, e.g. H123
    horse_name   TEXT NOT NULL,
    first_run    TEXT NOT NULL,
    last_run     TEXT NOT NULL,
    n_runs       INTEGER NOT NULL
);

CREATE TABLE runs (
    race_id         TEXT NOT NULL REFERENCES races(race_id),
    horse_code      TEXT NOT NULL REFERENCES horses(horse_code),
    jockey          TEXT,
    trainer         TEXT,
    draw            INTEGER,                -- barrier
    weight_carried  REAL,                   -- lbs (handicap weight)
    horse_weight    REAL,                   -- declared body weight, lbs
    win_odds        REAL,                   -- final win odds (market reference only)
    status          TEXT NOT NULL,          -- FIN / PU / UR / FE / DNF / TNP / DISQ
    finish_pos      INTEGER,                -- NULL for non-finishers
    dead_heat       INTEGER NOT NULL,       -- 1 if dead heat
    finish_time     REAL,                   -- seconds
    running_pos     TEXT,                   -- positions at calls, e.g. "4 2 2 1"
    early_pos       INTEGER,                -- position at first call
    sec1 REAL, sec2 REAL, sec3 REAL, sec4 REAL, sec5 REAL, sec6 REAL,
    PRIMARY KEY (race_id, horse_code)
);

CREATE INDEX idx_runs_horse ON runs(horse_code);
CREATE INDEX idx_races_date ON races(date);
