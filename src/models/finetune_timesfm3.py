import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch

from src.config import RANDOM_SEED
from src.evaluation.evaluate import evaluate_model, save_sweep_predictions, log_sweep, print_results
from src.models.foundation_common import forecast_inputs
from src.models.timesfm3_model import load_forecaster, make_predict_fn

CTX = 32  # every context is <= 32 starts = one input patch


def ffill(y):
    y = y.copy()
    idx = np.where(~np.isnan(y), np.arange(len(y)), 0)
    np.maximum.accumulate(idx, out=idx)
    y = y[idx]
    if np.isnan(y[0]):  # leading NaN -> first valid value
        y[np.isnan(y)] = y[~np.isnan(y)][0] if (~np.isnan(y)).any() else 0.0
    return y


def make_batch(b, full):
    B, P, K = len(b), b[0].past.shape[0], b[0].known.shape[0]
    tgt = np.zeros((B, 1, CTX), np.float32)
    mask = np.ones((B, CTX), bool)
    po = np.zeros((B, P, CTX), np.float32)
    pf = np.zeros((B, K, CTX + 1), np.float32)
    for j, s in enumerate(b):
        n = len(s.y)
        tgt[j, 0, CTX - n:] = ffill(s.y)
        mask[j, CTX - n:] = False
        po[j, :, CTX - n:] = s.past
        pf[j, :, CTX - n:CTX] = s.known
        pf[j, :, CTX] = s.known_next[:, 0]
    t = {"target": torch.from_numpy(tgt), "mask": torch.from_numpy(mask), "horizon": 1}
    if full:
        t["past_only_covariates"] = torch.from_numpy(po)
        t["past_future_covariates"] = torch.from_numpy(pf)
    return t


def main(a):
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

    fc = load_forecaster()
    model = fc.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # freeze the whole model ...
    trainable = list(model.transformer_stack.layers[-a.layers:].parameters()) + list(model.output_head.parameters())
    for p in trainable:
        p.requires_grad_(True)  # ... except the last blocks + output head
    n_train_params = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    levels = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])[None, :]
    decode = type(model).decode.__wrapped__  # decode without its @torch.no_grad

    def _nan_guard(module, inputs, output):
        if output.requires_grad:
            output.register_hook(lambda g: torch.nan_to_num(g, nan=0.0))  # padded steps gave NaN gradients
    model.output_head.register_forward_hook(_nan_guard)
    predict = make_predict_fn(fc)

    def val_mae():
        return float(np.mean(np.abs(predict(va_s, full) - y_va)))

    best = val_mae()
    best_step, best_state, log = 0, copy.deepcopy([p.detach().clone() for p in trainable]), [(0, best)]
    print(f"TimesFM-3 {a.setting}: {len(tr_idx)} train samples, training {n_train_params / 1e6:.1f}M params "
          f"(last {a.layers} blocks + head), zero-shot val MAE {best:.4f}", flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = rng.choice(tr_idx, a.batch, replace=False)
        out = decode(model, **make_batch([tr[i] for i in idx], full))  # (B, V, H, Q)
        q = out[:, 0, 0, :]
        diff = torch.from_numpy(y_tr[idx])[:, None] - q
        loss = torch.maximum(levels * diff, (levels - 1) * diff).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            with torch.no_grad():
                m = val_mae()
            log.append((step, m))
            print(f"  step {step:4d}  loss {loss.item():.4f}  val MAE {m:.4f}  ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)
            if m < best - 1e-4:
                best, best_step = m, step
                best_state = [p.detach().clone() for p in trainable]
    train_min = (time.time() - t0) / 60
    with torch.no_grad():
        for p, v in zip(trainable, best_state):
            p.copy_(v)

    df, te_sub, te = forecast_inputs(splits=("test",), limit=a.limit)
    t1 = time.time()
    med = np.asarray(predict(te, full), dtype=np.float64)
    infer_min = (time.time() - t1) / 60
    if a.limit:
        print("smoke test OK:", med[:5].round(3), f"train {train_min:.1f} min")
        return
    pred = pd.Series(med, index=te_sub["row"]).reindex(df.index)
    run = a.name or f"timesfm3_partial{a.layers}_ft_{a.setting}_lr{a.lr:g}_b{a.batch}_s{a.steps}" + (
        f"_frac{int(a.fraction * 100)}" if a.fraction < 1 else "")
    res = evaluate_model(f"timesfm3_ft_{a.setting}", df, pred, family="fine-tuned", splits=("test",),
                         record=a.record,
                         notes=f"partial fine-tune (last {a.layers} blocks + head, {n_train_params / 1e6:.0f}M params), "
                               f"{a.steps} steps x {a.batch}, lr {a.lr:g}, best step {best_step}")
    save_sweep_predictions(run, pred)
    r = res.iloc[0]
    log_sweep({"run": run, "model": "timesfm3", "setting": a.setting, "mode": f"partial (last {a.layers} blocks)",
               "steps": a.steps, "batch": a.batch, "lr": a.lr, "fraction": a.fraction,
               "train_horses": len(tr_idx), "best_val_loss": round(best, 4), "best_step": best_step,
               "train_min": round(train_min, 1), "infer_min": round(infer_min, 1), "test_mae": r.mae,
               "test_winner_hit": r.winner_hit, "test_spearman": r.spearman, "test_ndcg3": r.ndcg3,
               "recorded": a.record})
    print(f"{run}: best val MAE {best:.4f} at step {best_step}, train {train_min:.1f} min", flush=True)
    print_results(res.assign(model=run))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="history", choices=["history", "full"])
    ap.add_argument("--layers", type=int, default=2, help="number of last transformer blocks to train")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--name", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N test forecasts")
    main(ap.parse_args())
