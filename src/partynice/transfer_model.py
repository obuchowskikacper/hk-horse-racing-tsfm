import json
import time

import numpy as np

from src.config import METRICS_DIR, RANDOM_SEED, RESULTS_DIR
from src.evaluation.evaluate import load_features
from src.evaluation.metrics import race_metrics
from src.partynice.form_features import LBS_TO_KG, pack, race_vector, step_vector

NPZ = RESULTS_DIR / "checkpoints" / "form_lstm.npz"
INFO = METRICS_DIR / "form_lstm.json"


def hk_form_dataset(df):
    d = df.sort_values(["horse_code", "date", "race_id"]).reset_index(drop=True)
    d["w_kg"] = d.weight_carried * LBS_TO_KG
    d["w_rel"] = d.w_kg - d.groupby("race_id").w_kg.transform("mean")  # weight vs the field, in kg
    d["perf"] = np.where(d.finish_pos.isna(), 0.0, 1 - (d.finish_pos - 1) / (d.field_size - 1))  # 1 = winner, 0 = last
    contexts, races = [], []
    hist, prev_horse = [], None
    for r in d.itertuples(index=False):
        if r.horse_code != prev_horse:
            hist, prev_horse = [], r.horse_code
        contexts.append(list(hist))
        races.append(race_vector(r.field_size, r.w_rel, r.days_since_prev, len(hist)))
        hist.append(step_vector(r.finish_pos))
    x, tgt = pack(contexts, races)
    return d, x, tgt, d.perf.to_numpy(np.float32)


def train(hidden=64, lr=1e-3, batch=256, max_epochs=30, patience=4):
    import torch
    from torch import nn

    from src.models.deep_common import RecurrentEncoder, SeqRegressor

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    d, x, tgt, y = hk_form_dataset(load_features())
    ok = d.date >= "2020-09-01"  # skip fake debuts at data start
    tr = np.where(ok & (d.split == "train"))[0]
    va = np.where(d.split == "val")[0]
    X, T, Y = map(torch.from_numpy, (x, tgt, y))
    model = SeqRegressor(RecurrentEncoder(x.shape[2], hidden, "lstm"), tgt.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(X[idx[i:i + 8192]], T[idx[i:i + 8192]]) for i in range(0, len(idx), 8192)]).numpy()

    best, state, bad, log, t0 = np.inf, None, 0, [], time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = nn.functional.mse_loss(model(X[b], T[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = float(np.mean((predict(va) - y[va]) ** 2))
        log.append({"epoch": epoch, "val_mse": round(vl, 5)})
        print(f"  epoch {epoch:2d}  val MSE {vl:.5f}", flush=True)
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    pred = predict(np.arange(len(d)))
    sd = model.state_dict()
    np.savez(NPZ, W_ih=sd["encoder.rnn.weight_ih_l0"].numpy(), W_hh=sd["encoder.rnn.weight_hh_l0"].numpy(),
             b_ih=sd["encoder.rnn.bias_ih_l0"].numpy(), b_hh=sd["encoder.rnn.bias_hh_l0"].numpy(),
             h1_W=sd["head.0.weight"].numpy(), h1_b=sd["head.0.bias"].numpy(),
             h2_W=sd["head.3.weight"].numpy(), h2_b=sd["head.3.bias"].numpy())  # same layout as the app's NumPy LSTM
    d["pred"] = pred
    res = {}
    for split in ("val", "test"):
        s = d[d.split == split]
        res[split] = {k: round(v, 4) for k, v in race_metrics(s, "pred").items()}
    sigma = float(np.std(pred[va] - y[va]))
    info = {"hidden": hidden, "context": x.shape[1], "epochs": len(log), "best_val_mse": round(best, 5),
            "residual_sd_val": round(sigma, 4), "train_seconds": round(time.time() - t0, 1),
            "n_params": int(sum(p.numel() for p in model.parameters())), "hk_metrics": res, "log": log}
    INFO.write_text(json.dumps(info, indent=2))
    print(json.dumps({k: info[k] for k in ("epochs", "best_val_mse", "residual_sd_val", "n_params", "hk_metrics")}, indent=2))
    return info


if __name__ == "__main__":
    train()
