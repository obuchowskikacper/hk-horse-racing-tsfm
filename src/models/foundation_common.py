import time

import numpy as np
import pandas as pd
import torch

from src.config import METRICS_DIR
from src.evaluation.evaluate import evaluate_model, load_features, print_results
from src.features.sequences import KNOWN_COVS, PAST_COVS, load_sequences

RUNTIME_LOG = METRICS_DIR / "foundation_runtime.csv"


class Sample:
    __slots__ = ("y", "past", "known", "known_next")

    def __init__(self, seq, i):
        n = int(seq["length"][i])
        L = seq["ctx_y"].shape[1]
        self.y = seq["ctx_y"][i, L - n:]  # [n]   PI history (NaN = missing)
        self.past = seq["ctx_past"][i, :, L - n:]  # [P, n]
        self.known = seq["ctx_known"][i, :, L - n:]  # [K, n]
        self.known_next = seq["tgt_known"][i][:, None]  # [K, 1] upcoming race


def forecast_inputs(splits=("val", "test"), limit=None):
    df = load_features()
    seq = load_sequences()
    rows = seq["row"]
    keep = (df.has_history.to_numpy()[rows] == 1) & np.isin(df.split.to_numpy()[rows], splits)
    idx = np.where(keep)[0]
    if limit:
        idx = idx[:limit]
    sub = {k: v[idx] for k, v in seq.items()}
    samples = [Sample(sub, i) for i in range(len(idx))]
    return df, sub, samples


def run_foundation(name: str, predict_fn, settings=("history", "full"), limit=None, notes="",
                   splits=("test",)):
    torch.set_grad_enabled(False)
    df, sub, samples = forecast_inputs(splits=splits, limit=limit)
    results, runtimes = [], []
    for setting in settings:
        full = setting == "full"
        t0 = time.time()
        med = np.asarray(predict_fn(samples, full), dtype=np.float64)
        secs = time.time() - t0
        assert med.shape == (len(samples),) and np.isfinite(med).all(), "bad forecast output"
        model_name = f"{name}_{setting}"
        pred = pd.Series(med, index=sub["row"]).reindex(df.index)
        if limit:  # smoke test: write nothing
            print(model_name, "smoke test OK:", med[:5].round(3), f"{secs:.1f}s for {len(samples)}")
            continue
        results.append(evaluate_model(model_name, df, pred, family="foundation", splits=splits,
                                      notes=f"zero-shot; {notes}; inference {secs / 60:.1f} min CPU"))
        runtimes.append({"model": model_name, "n_forecasts": len(samples), "seconds": round(secs, 1),
                         "ms_per_forecast": round(1000 * secs / len(samples), 2)})
        print(f"{model_name}: {secs / 60:.1f} min", flush=True)
    if runtimes:
        rt = pd.DataFrame(runtimes)
        if RUNTIME_LOG.exists():
            old = pd.read_csv(RUNTIME_LOG)
            rt = pd.concat([old[~old.model.isin(rt.model)], rt], ignore_index=True)
        rt.to_csv(RUNTIME_LOG, index=False)
        print_results(pd.concat(results))


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


N_KNOWN, N_PAST = len(KNOWN_COVS), len(PAST_COVS)
