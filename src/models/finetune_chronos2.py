import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RESULTS_DIR
from src.evaluation.evaluate import evaluate_model, save_sweep_predictions, load_features, log_sweep, print_results
from src.features.sequences import KNOWN_COVS, PAST_COVS, _prepare
from src.models.chronos2_model import make_predict_fn
from src.models.foundation_common import forecast_inputs

CKPT_DIR = RESULTS_DIR / "checkpoints"


def horse_series(df: pd.DataFrame, splits, last_in=None, full=True, fraction=1.0):
    d = _prepare(df)
    d = d[d.split.isin(splits)].sort_values(["horse_code", "date", "race_id"])
    horses = d.horse_code.unique()
    if fraction < 1.0:
        rng = np.random.default_rng(RANDOM_SEED)
        horses = set(rng.choice(horses, int(round(fraction * len(horses))), replace=False))  # data-size experiment
        d = d[d.horse_code.isin(horses)]
    data = []
    for _, g in d.groupby("horse_code", sort=False):
        if g.pi.notna().sum() < 2:
            continue
        if last_in is not None and g.split.iloc[-1] != last_in:
            continue
        y = g.pi.to_numpy(np.float32)
        if full:
            data.append({"target": y,
                         "past_covariates": {c: g[c].to_numpy(np.float32) for c in KNOWN_COVS + PAST_COVS}})
        else:
            data.append(y)
    return data


def val_curve(out_dir):
    states = sorted(out_dir.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if not states:
        return {}
    st = json.loads(states[-1].read_text())  # latest checkpoint holds the whole history
    return {int(h["step"]): round(h["eval_loss"], 5) for h in st.get("log_history", []) if "eval_loss" in h}


def best_val_loss(out_dir):
    curve = val_curve(out_dir)
    return min((v, s) for s, v in curve.items()) if curve else (None, None)


def finetune(setting, mode, steps, batch, lr, fraction, run, every=None, patience=0, resume=False):
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_list_of_dicts
    from chronos.chronos2.trainer import Chronos2Trainer
    from transformers import EarlyStoppingCallback, TrainerCallback

    out_dir = CKPT_DIR / run
    summary = out_dir / "fit_summary.json"
    if resume and summary.exists():  # finished earlier, only forecasts missing
        s = json.loads(summary.read_text())
        ft = Chronos2Pipeline.from_pretrained(str(out_dir / "finetuned-ckpt"), device_map="cpu")
        return ft, s["train_seconds"], out_dir, s["train_horses"], s["best_val_loss"], s["best_step"]

    class Clock(TrainerCallback):  # training time summed over restarts
        def __init__(self):
            self.path = out_dir / "elapsed.txt"
            self.base, self.t0 = (float(self.path.read_text()) if self.path.exists() else 0.0), time.time()

        def on_save(self, args, state, control, **kw):
            self.path.write_text(f"{self.base + time.time() - self.t0:.0f}")

    df = load_features()
    full = setting == "full"
    train = horse_series(df, ["train"], full=full, fraction=fraction)  # one series per horse, train seasons only
    val = horse_series(df, ["train", "val"], last_in="val", full=full)  # validation loss for the best step
    n_train = len(train)
    if full:
        train = from_list_of_dicts(train, prediction_length=1, known_covariates_names=KNOWN_COVS)
        val = from_list_of_dicts(val, prediction_length=1, known_covariates_names=KNOWN_COVS)
    print(f"{run}: {n_train} training horses, {len(val)} validation horses", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    every = every or max(steps // 5, 1)
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    complete = [c for c in ckpts if (c / "trainer_state.json").exists()]
    for c in set(ckpts) - set(complete):
        shutil.rmtree(c, ignore_errors=True)  # half-written checkpoint from an interrupted save
    clock = Clock()
    curve = val_curve(out_dir)
    loss, step = best_val_loss(out_dir)
    if resume and patience and curve and sum(s > step for s in curve) >= patience:  # stopping rule already met
        ft = Chronos2Pipeline.from_pretrained(str(out_dir / f"checkpoint-{step}"), device_map="cpu")  # best step
        ft.save_pretrained(out_dir / "finetuned-ckpt")
        secs = clock.base
    else:
        if resume and complete:
            train_fn = Chronos2Trainer.train
            Chronos2Trainer.train = lambda self: train_fn(self, resume_from_checkpoint=str(complete[-1]))  # continue
        callbacks = [clock] + ([EarlyStoppingCallback(early_stopping_patience=patience)] if patience else [])
        base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
        ft = base.fit(train, prediction_length=1, validation_inputs=val, finetune_mode=mode,  # "lora" or "full"
                      learning_rate=lr, num_steps=steps, batch_size=batch, context_length=32, min_past=1,
                      output_dir=str(out_dir), remove_printer_callback=True, callbacks=callbacks,
                      logging_steps=max(every // 2, 1), eval_steps=every, save_steps=every,
                      save_only_model=not resume,  # optimizer state is needed to resume
                      restore_callback_states_from_checkpoint=resume)  # keeps the early-stopping counter
        secs = clock.base + time.time() - clock.t0
        curve = val_curve(out_dir)
        loss, step = best_val_loss(out_dir)
    summary.write_text(json.dumps({"train_seconds": round(secs), "train_horses": n_train, "best_val_loss": loss,
                                   "best_step": step, "val_curve": curve}, indent=1))
    for c in out_dir.glob("checkpoint-*"):  # keep only the final adapter / model
        shutil.rmtree(c, ignore_errors=True)
    return ft, secs, out_dir, n_train, loss, step


def main(a):
    df, sub, samples = forecast_inputs(splits=("test",), limit=a.limit)
    results = []
    for setting in a.settings:
        run = a.name or (f"chronos2_{a.mode}_{setting}_lr{a.lr:g}_b{a.batch}_s{a.steps}"
                         + (f"_frac{int(a.fraction * 100)}" if a.fraction < 1 else ""))
        ft, secs, out_dir, n_train, loss, step = finetune(setting, a.mode, a.steps, a.batch, a.lr,
                                                          a.fraction, run, a.eval_every, a.patience, a.resume)
        t1 = time.time()
        med = np.asarray(make_predict_fn(ft)(samples, setting == "full"), dtype=np.float64)
        infer = time.time() - t1
        if a.limit:  # smoke test: write nothing
            print(run, "smoke test OK:", med[:5].round(3), f"fine-tune {secs:.0f}s")
            shutil.rmtree(out_dir, ignore_errors=True)
            continue
        pred = pd.Series(med, index=sub["row"]).reindex(df.index)
        splits = ("test",)
        if a.val:  # also forecast val (for ensemble weights)
            _, vsub, vsamples = forecast_inputs(splits=("val",))
            vmed = np.asarray(make_predict_fn(ft)(vsamples, setting == "full"), dtype=np.float64)
            pred = pred.fillna(pd.Series(vmed, index=vsub["row"]).reindex(df.index))
            splits = ("val", "test")
        name = a.model_name or f"chronos2_ft_{setting}"
        notes = (f"{a.mode}, {a.steps} steps x {a.batch}, lr {a.lr:g}, {int(a.fraction * 100)}% horses"
                 + (f", early stopping, best step {step}" if a.patience else ""))
        res = evaluate_model(name, df, pred, family="fine-tuned", splits=splits, notes=notes,
                             record=a.record)
        res = res[res.split == "test"]
        results.append(res.assign(model=run))
        save_sweep_predictions(run, pred)
        r = res.iloc[0]
        log_sweep({"run": run, "model": "chronos2", "setting": setting, "mode": a.mode, "steps": a.steps,
                   "batch": a.batch, "lr": a.lr, "fraction": a.fraction, "train_horses": n_train,
                   "best_val_loss": loss, "best_step": step, "train_min": round(secs / 60, 1),
                   "infer_min": round(infer / 60, 1), "test_mae": r.mae, "test_winner_hit": r.winner_hit,
                   "test_spearman": r.spearman, "test_ndcg3": r.ndcg3, "recorded": a.record})
        if not a.record:
            shutil.rmtree(out_dir, ignore_errors=True)  # sweep runs: keep metrics only
        print(f"{run}: fine-tuned in {secs / 60:.1f} min, best val loss {loss} @ {step}", flush=True)
    if results:
        print_results(pd.concat(results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["history"])
    ap.add_argument("--mode", default="lora", choices=["lora", "full"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of training horses used")
    ap.add_argument("--name", default=None, help="run name (default: built from the recipe)")
    ap.add_argument("--model_name", default=None, help="leaderboard name (default: chronos2_ft_<setting>)")
    ap.add_argument("--record", action="store_true", help="write to leaderboard as chronos2_ft_<setting>")
    ap.add_argument("--val", action="store_true", help="also forecast the validation season")
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N test forecasts")
    ap.add_argument("--eval_every", type=int, default=None, help="validation + checkpoint interval (steps)")
    ap.add_argument("--patience", type=int, default=0, help="early stopping after N evals without gain")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in the run folder")
    main(ap.parse_args())
