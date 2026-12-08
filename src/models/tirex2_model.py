import argparse

import numpy as np
import torch

from src.models.foundation_common import run_foundation

BATCH = 256


def make_predict_fn():
    from tirex2 import TimeseriesType, load_model
    model = load_model("NX-AI/TiRex-2", device="cpu")
    q_levels = [round(float(q), 3) for q in model.quantiles]
    q_med = q_levels.index(0.5)

    def predict(samples, full):
        ts = []
        for s in samples:
            target = torch.tensor(s.y[None, :], dtype=torch.float32)
            if full:
                ts.append(TimeseriesType(
                    target=target,
                    past_covariates=torch.tensor(s.past, dtype=torch.float32),
                    future_covariates=torch.tensor(np.concatenate([s.known, s.known_next], axis=1),
                                                   dtype=torch.float32)))
            else:
                ts.append(TimeseriesType(target=target, past_covariates=None, future_covariates=None))
        outs = model.forecast(ts, prediction_length=1, output_type="numpy", batch_size=BATCH,
                              pad_context=False)
        return np.array([o[0, q_med, 0] for o in outs])  # [V_t, Q, H]

    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--settings", nargs="+", default=["history", "full"])
    a = ap.parse_args()
    run_foundation("tirex2", make_predict_fn(), settings=tuple(a.settings), limit=a.limit, notes="TiRex-2")
