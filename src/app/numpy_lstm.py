import numpy as np

from src.config import RESULTS_DIR

NPZ = RESULTS_DIR / "checkpoints" / "lstm_full.npz"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_inputs_np(seq: dict, full: bool = True):
    y = seq["ctx_y"]
    L = y.shape[1]
    observed = ~np.isnan(y)
    real = np.arange(L)[None, :] >= (L - seq["length"][:, None])
    steps = [np.nan_to_num(y)[..., None], observed[..., None], real[..., None]]
    if full:
        steps += [seq["ctx_known"].transpose(0, 2, 1), seq["ctx_past"].transpose(0, 2, 1)]
    x = np.concatenate(steps, axis=-1).astype(np.float32)
    tgt = seq["tgt_known"].astype(np.float32) if full else np.zeros((len(y), 0), np.float32)
    return x, tgt


class NumpyLSTM:
    def __init__(self, path=NPZ):
        w = np.load(path)
        self.W_ih, self.W_hh = w["W_ih"], w["W_hh"]
        self.b = w["b_ih"] + w["b_hh"]
        self.h1_W, self.h1_b, self.h2_W, self.h2_b = w["h1_W"], w["h1_b"], w["h2_W"], w["h2_b"]
        self.H = self.W_hh.shape[1]

    def __call__(self, x, tgt):
        n, L, _ = x.shape
        h = np.zeros((n, self.H), np.float32)
        c = np.zeros((n, self.H), np.float32)
        for t in range(L):  # PyTorch gate order: input, forget, cell, output
            g = x[:, t] @ self.W_ih.T + h @ self.W_hh.T + self.b
            i, f, gg, o = np.split(g, 4, axis=1)
            c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(gg)
            h = _sigmoid(o) * np.tanh(c)
        z = np.maximum(np.concatenate([h, tgt], axis=1) @ self.h1_W.T + self.h1_b, 0.0)
        return (z @ self.h2_W.T + self.h2_b)[:, 0]


def export_and_verify():
    import torch

    from src.evaluation.evaluate import load_features
    from src.features.sequences import load_sequences
    from src.models.deep_common import load_checkpoint, make_inputs

    model, full = load_checkpoint("lstm_full")
    sd = model.state_dict()
    np.savez(NPZ, W_ih=sd["encoder.rnn.weight_ih_l0"].numpy(), W_hh=sd["encoder.rnn.weight_hh_l0"].numpy(),
             b_ih=sd["encoder.rnn.bias_ih_l0"].numpy(), b_hh=sd["encoder.rnn.bias_hh_l0"].numpy(),
             h1_W=sd["head.0.weight"].numpy(), h1_b=sd["head.0.bias"].numpy(),
             h2_W=sd["head.3.weight"].numpy(), h2_b=sd["head.3.bias"].numpy())
    seq = load_sequences(load_features())
    sel = {k: v[:2000] for k, v in seq.items()}
    x, tgt = make_inputs(sel, full)
    with torch.no_grad():
        ref = model(x, tgt).numpy()
    out = NumpyLSTM()(*make_inputs_np(sel, full))
    print(f"exported {NPZ.name}; max |numpy - torch| = {np.abs(out - ref).max():.2e} on 2000 forecasts")


if __name__ == "__main__":
    export_and_verify()
