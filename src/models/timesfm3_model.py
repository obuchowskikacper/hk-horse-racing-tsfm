import argparse

import numpy as np

from src.models.foundation_common import run_foundation

BATCH = 128


def load_forecaster():
    from timesfm3 import TimesFM3Forecaster
    return TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu",
                                              per_core_batch_size=BATCH)


def make_predict_fn(fc=None):
    fc = fc or load_forecaster()

    def predict(samples, full):
        contexts = [s.y.astype(np.float32) for s in samples]
        kw = {}
        if full:
            kw["past_only_covariates"] = [s.past for s in samples]
            kw["past_future_covariates"] = [np.concatenate([s.known, s.known_next], axis=1) for s in samples]
        outs = fc.predict_batch(contexts=contexts, horizon=1, **kw)
        return np.array([np.ravel(o.forecast)[0] for o in outs])

    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run_foundation("timesfm3", make_predict_fn(), limit=a.limit, notes="TimesFM-3.0")
