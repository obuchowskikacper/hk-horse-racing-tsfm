import runpy
import sys
import time

MODELS = ["chronos2", "timesfm3", "timestral", "tirex2"]

if __name__ == "__main__":
    chosen = sys.argv[1:] or MODELS
    for m in chosen:
        print(f"\n=== {m}", flush=True)
        t0 = time.time()
        sys.argv = [f"src.models.{m}_model"]
        runpy.run_module(f"src.models.{m}_model", run_name="__main__")
        print(f"--- {m} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    sys.argv = ["src.evaluation.compare_models"]
    runpy.run_module("src.evaluation.compare_models", run_name="__main__")
