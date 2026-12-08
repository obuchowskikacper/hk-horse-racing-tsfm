import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch

from src.config import RANDOM_SEED
from src.evaluation.evaluate import evaluate_model, save_sweep_predictions, log_sweep, print_results
from src.models.foundation_common import forecast_inputs
from src.models.timestral_model import make_batch, make_predict_fn


def pinball(q, y, levels):
    diff = y[:, None] - q
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def tensors(fc, b, full, flip=False):
    ctx, kw = make_batch(b, full)
    if flip:
        ctx = -ctx
        kw = {k: -v for k, v in kw.items()}
    inputs, mask = fc._as_context(ctx, None)
    B, _, T = inputs.shape
    past = fc._as_covariates(kw.get("past_covariates"), B, T, "past_covariates")
    known = fc._as_covariates(kw.get("known_covariates"), B, T + 1, "known_covariates")
    return inputs, mask, past, known


def main(a):
    from timestral import TimestralForecaster

    torch.manual_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    full = a.setting == "full"
    df, tr_sub, tr = forecast_inputs(splits=("train",))
    y_tr = df.pi.to_numpy()[tr_sub["row"]].astype(np.float32)
    tr_idx = np.where(~np.isnan(y_tr))[0]
    if a.fraction < 1:
        tr_idx = rng.choice(tr_idx, int(a.fraction * len(tr_idx)), replace=False)
    _, va_sub, va = forecast_inputs(splits=("val",))
    y_va = df.pi.to_numpy()[va_sub["row"]]
    va_idx = rng.choice(np.where(~np.isnan(y_va))[0], a.val_size, replace=False)
    va_s, y_va = [va[i] for i in va_idx], y_va[va_idx]

    fc = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{a.size}", device="cpu")
    levels = torch.tensor(fc.quantile_levels, dtype=torch.float32)[None, :]
    params = [p for p in fc.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    predict = make_predict_fn(fc=fc)

    def val_mae():
        with torch.no_grad():
            return float(np.mean(np.abs(predict(va_s, full) - y_va)))

    best = val_mae()
    best_step, best_state, log = 0, copy.deepcopy(fc.model.state_dict()), [(0, best)]
    print(f"{a.size} {a.setting}: {len(tr_idx)} train samples, zero-shot val MAE {best:.4f}", flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        flip = bool(rng.random() < 0.5)  # sign-flip augmentation
        idx = rng.choice(tr_idx, a.batch, replace=False)
        b = [tr[i] for i in idx]
        y = torch.from_numpy(y_tr[idx])
        inputs, mask, past, known = tensors(fc, b, full, flip)
        if flip:
            y = -y
        q = fc._forecast_raw(inputs, mask, 1, past_covariates=past, known_covariates=known)
        loss = pinball(q[:, 0, 0, :], y, levels)  # quantile loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            m = val_mae()
            log.append((step, m))
            print(f"  step {step:4d}  loss {loss.item():.4f}  val MAE {m:.4f}  ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)
            if m < best - 1e-4:  # keep the best step on val
                best, best_step, best_state = m, step, copy.deepcopy(fc.model.state_dict())
    train_min = (time.time() - t0) / 60
    fc.model.load_state_dict(best_state)

    df, te_sub, te = forecast_inputs(splits=("test",), limit=a.limit)
    t1 = time.time()
    med = np.asarray(predict(te, full), dtype=np.float64)
    infer_min = (time.time() - t1) / 60
    if a.limit:  # smoke test: write nothing
        print("smoke test OK:", med[:5].round(3), f"train {train_min:.1f} min")
        return
    pred = pd.Series(med, index=te_sub["row"]).reindex(df.index)
    tag = "" if a.size == "209M" else f"_{a.size.lower()}"
    name = f"timestral{tag}_ft_{a.setting}"
    run = a.name or f"timestral_{a.size}_full_ft_{a.setting}_lr{a.lr:g}_b{a.batch}_s{a.steps}" + (
        f"_frac{int(a.fraction * 100)}" if a.fraction < 1 else "")
    res = evaluate_model(name, df, pred, family="fine-tuned", splits=("test",), record=a.record,
                         notes=f"Timestral-{a.size}, full fine-tune, {a.steps} steps x {a.batch}, lr {a.lr:g}, "
                               f"best step {best_step}")
    save_sweep_predictions(run, pred)
    r = res.iloc[0]
    log_sweep({"run": run, "model": f"timestral-{a.size}", "setting": a.setting, "mode": "full",
               "steps": a.steps, "batch": a.batch, "lr": a.lr, "fraction": a.fraction,
               "train_horses": len(tr_idx), "best_val_loss": round(best, 4), "best_step": best_step,
               "train_min": round(train_min, 1), "infer_min": round(infer_min, 1), "test_mae": r.mae,
               "test_winner_hit": r.winner_hit, "test_spearman": r.spearman, "test_ndcg3": r.ndcg3,
               "recorded": a.record})
    print(f"{run}: best val MAE {best:.4f} at step {best_step}, train {train_min:.1f} min", flush=True)
    print_results(res.assign(model=run))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="28M")
    ap.add_argument("--setting", default="history", choices=["history", "full"])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--val-size", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--name", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N test forecasts")
    main(ap.parse_args())
