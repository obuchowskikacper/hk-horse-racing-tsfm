import json

import numpy as np
import pandas as pd

from src.app.numpy_lstm import NumpyLSTM
from src.config import DATA_DIR, METRICS_DIR, RANDOM_SEED, RESULTS_DIR
from src.partynice.form_features import pack, race_vector, step_vector
from src.partynice.transfer_model import NPZ

OUT_DIR = RESULTS_DIR / "partynice"
MEETING_JSON = DATA_DIR / "partynice" / "meeting_2026-11-11.json"  # written by src/partynice/parse.py
N_SIM = 20000
JUMPS = {"hurdle", "steeplechase"}


def load_meeting(path=MEETING_JSON):
    data = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(data["races"]), pd.DataFrame(data["runners"])


def context_for(form, race_discipline):
    same = [f for f in form if (f["discipline"] in JUMPS) == (race_discipline in JUMPS)]
    use = same if len(same) >= 2 else form  # same discipline form if >= 2 starts
    return [step_vector(f["pos"]) for f in use]


def predict_meeting(races=None, runners=None):
    if races is None:
        races, runners = load_meeting()
    sigma = json.loads((METRICS_DIR / "form_lstm.json").read_text())["residual_sd_val"]
    model = NumpyLSTM(NPZ)
    rng = np.random.default_rng(RANDOM_SEED)
    out = []
    for race in races.itertuples(index=False):
        r = runners[(runners.race_no == race.race_no) & (runners.status != "non-runner")].copy()  # starters only
        w_rel = r.weight - r.weight.mean()
        ctx = [context_for(f, race.discipline) for f in r.form]
        feats = [race_vector(len(r), w, dsl, len(f)) for w, dsl, f in zip(w_rel, r.days_since_last, r.form)]
        x, tgt = pack(ctx, feats)
        score = model(x, tgt)
        sims = score[None, :] + rng.normal(0, sigma, size=(N_SIM, len(r)))  # 20,000 simulated races
        order = np.argsort(-sims, axis=1)
        r["model_score"] = score.round(4)
        r["p_win"] = np.bincount(order[:, 0], minlength=len(r)) / N_SIM
        r["p_top3"] = np.bincount(order[:, :3].ravel(), minlength=len(r)) / N_SIM
        r["model_rank"] = (-score).argsort().argsort() + 1
        r["discipline"] = race.discipline
        out.append(r)
    return races, pd.concat(out, ignore_index=True)


def summarise(races, pred):
    rows = []
    for race in races.itertuples(index=False):
        r = pred[pred.race_no == race.race_no]
        winner = r[r.finish_pos == 1].iloc[0]
        pick = r.sort_values("model_rank").iloc[0]
        top_stars = r[r.stars == r.stars.max()]
        pos = r.finish_pos.fillna(len(r) + 1)
        rows.append({"race_no": race.race_no, "race": race.name, "discipline": race.discipline, "distance": race.distance,
                     "runners": len(r), "winner": winner.horse, "winner_stars": int(winner.stars),
                     "winner_model_rank": int(winner.model_rank), "winner_p_win": round(float(winner.p_win), 3),
                     "model_pick": pick.horse, "model_pick_pos": "DNF" if pd.isna(pick.finish_pos) else int(pick.finish_pos),
                     "model_pick_p_win": round(float(pick.p_win), 3), "model_hit": bool(pick.finish_pos == 1),
                     "model_top3": bool(pick.finish_pos <= 3),
                     "stars_top": ", ".join(top_stars.horse), "stars_hit": round(float((top_stars.finish_pos == 1).mean()), 3),  # random pick among top-rated
                     "random_hit": round(1 / len(r), 3),
                     "model_spearman": round(float(np.corrcoef(r.model_rank, pos.rank())[0, 1]), 3),
                     "stars_spearman": round(float(np.corrcoef(-r.stars.rank(), pos.rank())[0, 1]), 3)})
    s = pd.DataFrame(rows)
    total = {"races": len(s), "model_winners": int(s.model_hit.sum()), "model_top3": int(s.model_top3.sum()),
             "stars_winners_expected": round(float(s.stars_hit.sum()), 2), "random_winners_expected": round(float(s.random_hit.sum()), 2),
             "mean_winner_p_win": round(float(s.winner_p_win.mean()), 3), "model_spearman": round(float(s.model_spearman.mean()), 3),
             "stars_spearman": round(float(s.stars_spearman.mean()), 3)}
    return s, total


def main():
    races, pred = predict_meeting()
    summary, total = summarise(races, pred)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["race_no", "number", "horse", "discipline", "weight", "days_since_last", "n_starts", "stars", "model_score",
            "model_rank", "p_win", "p_top3", "status", "finish_pos"]
    pred[cols].to_csv(OUT_DIR / "predictions_2026-11-11.csv", index=False)
    summary.to_csv(OUT_DIR / "summary_2026-11-11.csv", index=False)
    (OUT_DIR / "totals_2026-11-11.json").write_text(json.dumps(total, indent=2))
    pd.set_option("display.width", 250)
    print(summary.drop(columns=["race"]).to_string(index=False))
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
