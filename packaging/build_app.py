import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEP = os.pathsep  # ';' on Windows, ':' elsewhere

DATA = [
    ("src", "src"),
    ("data/hk_racing.db", "data"),
    ("data/processed/runs_features.parquet", "data/processed"),
    ("data/examples", "data/examples"),
    ("results/checkpoints/lstm_full.npz", "results/checkpoints"),
    ("results/predictions/lstm_full.parquet", "results/predictions"),
    ("results/checkpoints/form_lstm.npz", "results/checkpoints"),
    ("data/partynice/meeting_2026-11-11.json", "data/partynice"),
    ("results/metrics/leaderboard.csv", "results/metrics"),
    ("results/metrics/form_lstm.json", "results/metrics"),
    ("results/metrics/market_comparison.json", "results/metrics"),
    ("results/metrics/finetune_sweeps.csv", "results/metrics"),
    ("results/figures/model_comparison.png", "results/figures"),
    ("results/figures/market_vs_model.png", "results/figures"),
    ("results/figures/finetune_long.png", "results/figures"),
    ("assets", "assets"),
]

cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "HKRacePredictor",
       "--onedir", "--console",
       "--collect-all", "streamlit", "--collect-all", "altair", "--collect-all", "pyarrow",
       "--copy-metadata", "streamlit",
       "--hidden-import", "pandas", "--hidden-import", "numpy",
       "--exclude-module", "torch", "--exclude-module", "sklearn", "--exclude-module", "xgboost",
       "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build")]
for src, dst in DATA:
    cmd += ["--add-data", f"{ROOT / src}{SEP}{dst}"]
cmd.append(str(ROOT / "src" / "app" / "launcher.py"))

print(" ".join(cmd))
subprocess.run(cmd, check=True, cwd=ROOT)
print(f"\nDone: {ROOT / 'dist' / 'HKRacePredictor'}")
