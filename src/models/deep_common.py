import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import METRICS_DIR, RANDOM_SEED, RESULTS_DIR
from src.evaluation.evaluate import evaluate_model, load_features, print_results
from src.features.sequences import KNOWN_COVS, PAST_COVS, load_sequences

torch.set_num_threads(max(1, torch.get_num_threads()))


def make_inputs(seq: dict, full: bool):
    y = seq["ctx_y"]
    observed = ~np.isnan(y)
    L = y.shape[1]
    real = np.arange(L)[None, :] >= (L - seq["length"][:, None])  # not left padding
    steps = [np.nan_to_num(y)[..., None], observed[..., None], real[..., None]]
    if full:
        steps += [seq["ctx_known"].transpose(0, 2, 1), seq["ctx_past"].transpose(0, 2, 1)]
    x = np.concatenate(steps, axis=-1).astype(np.float32)
    tgt = seq["tgt_known"].astype(np.float32) if full else np.zeros((len(y), 0), np.float32)
    return torch.from_numpy(x), torch.from_numpy(tgt)


class RecurrentEncoder(nn.Module):
    def __init__(self, n_in, hidden, cell="lstm"):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(n_in, hidden, batch_first=True)
        self.out_dim = hidden

    def forward(self, x):
        out, _ = self.rnn(x)
        return out[:, -1]


class CausalConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(ch_in, ch_out, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(ch_out, ch_out, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):  # x: [N, C, L]
        h = torch.relu(self.conv1(nn.functional.pad(x, (self.pad, 0))))
        h = self.drop(torch.relu(self.conv2(nn.functional.pad(self.drop(h), (self.pad, 0)))))
        return torch.relu(h + self.skip(x))


class TCNEncoder(nn.Module):
    def __init__(self, n_in, hidden, kernel=3, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        layers, ch = [], n_in
        for d in dilations:
            layers.append(CausalConvBlock(ch, hidden, kernel, d, dropout))
            ch = hidden
        self.net = nn.Sequential(*layers)
        self.out_dim = hidden

    def forward(self, x):  # x: [N, L, F]
        return self.net(x.transpose(1, 2))[:, :, -1]


class SeqRegressor(nn.Module):
    def __init__(self, encoder, n_tgt, hidden=64):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(encoder.out_dim + n_tgt, hidden), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x, tgt):
        return self.head(torch.cat([self.encoder(x), tgt], dim=1)).squeeze(1)


def build_encoder(kind, n_in, hidden):
    if kind in ("rnn", "lstm"):
        return RecurrentEncoder(n_in, hidden, cell=kind)
    if kind == "tcn":
        return TCNEncoder(n_in, hidden)
    raise ValueError(kind)


def _predict(model, x, tgt, batch=4096):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch], tgt[i:i + batch]) for i in range(0, len(x), batch)]).numpy()


def train_model(kind: str, full: bool, hidden=64, lr=1e-3, batch=256, max_epochs=40, patience=5):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    df = load_features()
    seq = load_sequences()
    x, tgt = make_inputs(seq, full)
    split = df.split.to_numpy()[seq["row"]]
    y = df.pi.to_numpy()[seq["row"]].astype(np.float32)
    hist = df.has_history.to_numpy()[seq["row"]] == 1
    ok = hist & ~np.isnan(y)
    tr = np.where(ok & (split == "train"))[0]  # 2020-01 .. 2024-08
    va = np.where(ok & (split == "val"))[0]  # 2024/25, early stopping only
    y_t = torch.from_numpy(np.nan_to_num(y))

    model = SeqRegressor(build_encoder(kind, x.shape[2], hidden), tgt.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, log = np.inf, None, 0, []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = nn.functional.mse_loss(model(x[b], tgt[b]), y_t[b])  # error of the next-start PI
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stable LSTM training
            opt.step()
        val_mae = float(np.mean(np.abs(_predict(model, x[va], tgt[va]) - y[va])))
        log.append({"epoch": epoch, "val_mae": val_mae})
        print(f"  epoch {epoch:2d}  val MAE {val_mae:.4f}", flush=True)
        if val_mae < best - 1e-4:  # keep the best epoch on val
            best, bad = val_mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    train_time = time.time() - t0
    pred = pd.Series(_predict(model, x, tgt), index=seq["row"])
    n_params = sum(p.numel() for p in model.parameters())
    return model, pred, {"best_val_mae": best, "epochs": len(log), "train_seconds": round(train_time, 1),
                         "n_params": n_params, "log": log}


CKPT_DIR = RESULTS_DIR / "checkpoints"


def save_checkpoint(model, kind, full, name, hidden=64):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "full": full, "hidden": hidden, "state_dict": model.state_dict()},
               CKPT_DIR / f"{name}.pt")


def load_checkpoint(name):
    ck = torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu")
    n_in = 3 + (len(KNOWN_COVS) + len(PAST_COVS) if ck["full"] else 0)
    model = SeqRegressor(build_encoder(ck["kind"], n_in, ck["hidden"]), len(KNOWN_COVS) if ck["full"] else 0)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["full"]


def run(kind: str, variants=(False, True)) -> None:
    df = load_features()
    results, info = [], {}
    for full in variants:
        name = f"{kind}_{'full' if full else 'history'}"
        print(name)
        model, pred, meta = train_model(kind, full)
        save_checkpoint(model, kind, full, name)
        info[name] = meta
        results.append(evaluate_model(name, df, pred.reindex(df.index), family="deep",
                                      notes=f"epochs={meta['epochs']}, params={meta['n_params']}, "
                                            f"train {meta['train_seconds']}s CPU"))
    path = METRICS_DIR / f"{kind}_training.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **info}, indent=2))
    print_results(pd.concat(results))
