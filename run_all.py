import argparse
import runpy
import sys
import time

STEPS = [
    (1, "src.data.download_raw", "download raw HKJC results"),
    (1, "src.data.build_database", "build SQLite database"),
    (2, "src.features.build_dataset", "performance index + features"),
    (2, "src.eda", "EDA figures"),
    (3, "src.models.naive_baselines", "naive baselines + market reference"),
    (3, "src.models.xgboost_model", "XGBoost"),
    (3, "src.evaluation.compare_models", "leaderboard + comparison figure"),
    (3, "src.evaluation.market_comparison", "model vs betting market"),
    (3, "src.evaluation.finetune_figures", "fine-tuning figure"),
    (3, "src.evaluation.finetune_long", "longer fine-tuning vs 300 steps"),
    (4, "src.partynice.parse", "Partynice 11.11.2026: parse programme + results"),
    (4, "src.partynice.predict", "Partynice 11.11.2026: predictions"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    start = ap.parse_args().start
    for stage, module, label in STEPS:
        if stage < start:
            continue
        print(f"\n=== stage {stage}: {label} ({module})")
        t0 = time.time()
        sys.argv = [module]
        runpy.run_module(module, run_name="__main__")
        print(f"--- done in {time.time() - t0:.1f}s")
