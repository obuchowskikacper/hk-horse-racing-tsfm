from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "hk_racing.db"
RAW_ZIP = RAW_DIR / "hkjc_results_2020_2026.zip"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"

SOURCE_REPO = "Ashkku0909/hkjc-racing-ml"
SOURCE_COMMIT = "7d4d495f6412cb49c3514934cb6bf5bd53a858ca"
SOURCE_SUBDIR = "data/raw_csvs"
SOURCE_RAW_URL = (
    f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{SOURCE_SUBDIR}/{{name}}"
)

TRAIN_END = "2024-08-31"  # train: 2020-01-01 .. 2024-08-31 (4.5 seasons)
VAL_END = "2025-08-31"  # val:   2024/25 season

MIN_HISTORY = 1  # starts needed for a model forecast
MAX_CONTEXT = 32  # max past starts per forecast
RANDOM_SEED = 42

for _d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, METRICS_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)
