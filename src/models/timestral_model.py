import argparse

import numpy as np

from src.models.foundation_common import batches, run_foundation

BATCH = 64


def make_batch(b, full):
    L = max(len(s.y) for s in b)
    ctx = np.full((len(b), L), np.nan, np.float32)
    past = np.full((len(b), b[0].past.shape[0], L), np.nan, np.float32)
    known = np.full((len(b), b[0].known.shape[0], L + 1), np.nan, np.float32)
    for j, s in enumerate(b):
        n = len(s.y)
        ctx[j, L - n:] = s.y
        past[j, :, L - n:] = s.past
        known[j, :, L - n:L] = s.known
        known[j, :, L] = s.known_next[:, 0]
    kw = {"past_covariates": past, "known_covariates": known} if full else {}
    return ctx, kw


def make_predict_fn(size: str = "209M", fc=None):
    if fc is None:
        from timestral import TimestralForecaster
        fc = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}", device="cpu")

    def predict(samples, full):
        out = []
        for b in batches(samples, BATCH):
            ctx, kw = make_batch(b, full)
            f = fc.forecast(ctx, prediction_length=1, clip_nonnegative=False, **kw)
            out.append(f.median[:, 0, 0].cpu().numpy())  # [B, V, H]
        return np.concatenate(out)

    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="209M")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    name = "timestral" if a.size == "209M" else f"timestral_{a.size.lower()}"
    run_foundation(name, make_predict_fn(a.size), limit=a.limit, notes=f"Timestral-{a.size}")
