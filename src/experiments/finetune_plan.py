import argparse
import subprocess
import sys
import time

import pandas as pd

from src.evaluation.evaluate import SWEEP_LOG, SWEEP_PRED_DIR, load_features, promote_sweep_run

PY = sys.executable


def done(run):
    return SWEEP_LOG.exists() and run in set(pd.read_csv(SWEEP_LOG).run)


def sh(module, *args, run=None, log=None):
    if run and done(run):
        print(f"[skip] {run}", flush=True)
        return
    cmd = [PY, "-u", "-m", module, *map(str, args)]
    print(f"[{time.strftime('%H:%M')}] {' '.join(cmd[3:])}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M')}] exit {r.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)


def best_chronos_lora_lr():
    s = pd.read_csv(SWEEP_LOG)
    s = s[(s.model == "chronos2") & (s.setting == "history") & (s["mode"] == "lora") & (s.fraction == 1.0)]
    return float(s.sort_values("best_val_loss").iloc[0].lr)


def main(only):
    log = open("results/metrics/finetune_plan.log", "a")
    want = lambda k: not only or k in only  # noqa: E731

    if want("chronos2"):
        for extra in (["--lr", "5e-5"], ["--lr", "2e-4"], ["--lr", "1e-3"], ["--mode", "full", "--lr", "1e-5"]):
            mode = "full" if "full" in extra else "lora"
            lr = float(extra[-1])
            sh("src.models.finetune_chronos2", "--settings", "history", "--batch", 128, "--steps", 300, *extra,
               run=f"chronos2_{mode}_history_lr{lr:g}_b128_s300", log=log)
        lr = best_chronos_lora_lr()
        print(f"best Chronos-2 LoRA lr by validation loss: {lr:g}", flush=True)
        for frac in (0.1, 0.25, 0.5):
            sh("src.models.finetune_chronos2", "--settings", "history", "--batch", 128, "--steps", 300,
               "--lr", lr, "--fraction", frac,
               run=f"chronos2_lora_history_lr{lr:g}_b128_s300_frac{int(frac * 100)}", log=log)

    if want("timestral"):
        sh("src.models.timestral_model", "--size", "28M", log=log)  # zero-shot 28M
        for setting in ("history", "full"):
            sh("src.models.finetune_timestral", "--size", "28M", "--setting", setting, "--steps", 600,
               "--batch", 64, "--lr", 3e-5, "--record",
               run=f"timestral_28M_full_ft_{setting}_lr3e-05_b64_s600", log=log)
        sh("src.models.finetune_timestral", "--size", "209M", "--setting", "history", "--steps", 400,
           "--batch", 64, "--lr", 1e-5, "--record", run="timestral_209M_full_ft_history_lr1e-05_b64_s400", log=log)

    if want("timesfm3"):
        sh("src.models.finetune_timesfm3", "--setting", "history", "--steps", 300, "--batch", 32,
           "--lr", 3e-5, "--record", run="timesfm3_partial2_ft_history_lr3e-05_b32_s300", log=log)

    if want("chronos2_final"):
        lr = best_chronos_lora_lr()
        run = f"chronos2_lora_history_lr{lr:g}_b128_s300"
        if (SWEEP_PRED_DIR / f"{run}.parquet").exists():  # promote the best sweep run
            print(f"[promote] {run} -> chronos2_ft_history", flush=True)
            promote_sweep_run(run, "chronos2_ft_history", load_features(),
                              notes=f"LoRA, 300 steps x 128, lr {lr:g} (best lr by validation loss)")
        else:
            sh("src.models.finetune_chronos2", "--settings", "history", "--batch", 128, "--steps", 300,
               "--lr", lr, "--record", "--name", "chronos2_final_history", run="chronos2_final_history", log=log)
        sh("src.models.finetune_chronos2", "--settings", "full", "--mode", "full", "--batch", 256,
           "--steps", 300, "--lr", 1e-5, "--record", "--val", "--name", "chronos2_fullft_full_final",
           run="chronos2_fullft_full_final", log=log)

    if want("chronos2_long"):  # final full recipe, up to 2000 steps + early stop
        sh("src.models.finetune_chronos2", "--settings", "full", "--mode", "full", "--batch", 256, "--steps", 2000,
           "--lr", 1e-5, "--eval_every", 200, "--patience", 3, "--resume", "--record", "--val",
           "--name", "chronos2_fullft_full_long", "--model_name", "chronos2_ft_full_long",
           run="chronos2_fullft_full_long", log=log)

    if want("ensemble"):
        sh("src.models.ensemble", log=log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    main(ap.parse_args().only)
