import numpy as np

CTX = 16  # past starts fed to the form model
STEP_FEATS = ["won", "top3", "pos_scaled", "dnf", "real"]
RACE_FEATS = ["log_field", "weight_rel_kg", "log_rest", "debut", "log_prev"]
LBS_TO_KG = 0.4536


def step_vector(pos):
    if pos is None or (isinstance(pos, float) and np.isnan(pos)):
        return [0.0, 0.0, 1.0, 1.0, 1.0]  # did not finish = worst position
    pos = int(pos)
    return [float(pos == 1), float(pos <= 3), (min(pos, 10) - 1) / 9.0, 0.0, 1.0]


def race_vector(field, weight_rel_kg, rest_days, n_prev):
    debut = n_prev == 0 or rest_days is None or (isinstance(rest_days, float) and np.isnan(rest_days))
    return [np.log(field), weight_rel_kg, 0.0 if debut else np.log1p(min(rest_days, 400)), float(debut), np.log1p(min(n_prev, 60))]


def pack(contexts, races):
    n = len(contexts)
    x = np.zeros((n, CTX, len(STEP_FEATS)), np.float32)  # left-padded, oldest start first
    for i, steps in enumerate(contexts):
        steps = steps[-CTX:]
        if steps:
            x[i, CTX - len(steps):] = np.asarray(steps, np.float32)
    return x, np.asarray(races, np.float32)
