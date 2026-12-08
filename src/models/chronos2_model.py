import argparse

import numpy as np

from src.features.sequences import KNOWN_COVS, PAST_COVS
from src.models.foundation_common import run_foundation

BATCH_SERIES = 2048  # Chronos counts target + covariate rows


def make_predict_fn(pipe=None):
    if pipe is None:
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")

    def predict(samples, full):
        if full:
            inputs = [{"target": s.y.astype(np.float32),
                       "past_covariates": {**{c: s.known[k] for k, c in enumerate(KNOWN_COVS)},
                                           **{c: s.past[k] for k, c in enumerate(PAST_COVS)}},
                       "future_covariates": {c: s.known_next[k] for k, c in enumerate(KNOWN_COVS)}}
                      for s in samples]
        else:
            inputs = [s.y.astype(np.float32) for s in samples]
        preds = pipe.predict(inputs, prediction_length=1, batch_size=BATCH_SERIES)
        q_med = pipe.quantiles.index(0.5)
        return np.array([p[0, q_med, 0].item() for p in preds])

    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run_foundation("chronos2", make_predict_fn(), limit=a.limit, notes="Chronos-2 (120M)")
