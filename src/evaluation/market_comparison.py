import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, METRICS_DIR, PRED_DIR, RANDOM_SEED
from src.evaluation.evaluate import load_features
from src.plot_style import COLORS, MUTED, TEXT_2, apply_style

MODEL = "lstm_full"
N_SIM = 5000
OUT = METRICS_DIR / "market_comparison.json"


def model_probs(d, sigma, rng):
    p = np.zeros(len(d))
    for _, idx in d.groupby("race_id").indices.items():  # Monte Carlo race simulation, as in the app
        sims = d.pred_pi.to_numpy()[idx][None, :] + rng.normal(0, sigma, size=(N_SIM, len(idx)))
        p[idx] = np.bincount(sims.argmax(axis=1), minlength=len(idx)) / N_SIM
    return np.clip(p, 0.5 / N_SIM, None)


def race_table(split):
    df = load_features()
    pred = pd.read_parquet(PRED_DIR / f"{MODEL}.parquet")[["race_id", "horse_code", "pred_pi"]]
    d = df[df.split.isin(["val", split])].merge(pred, on=["race_id", "horse_code"], how="left")
    val = d[(d.split == "val") & d.pi.notna() & (d.has_history == 1)]
    sigma = float((val.pi - val.pred_pi).std())  # forecast error SD on val
    d = d[d.split == split].reset_index(drop=True)
    d["mkt_score"] = -np.log(d.win_odds)  # favourite = shortest odds
    d["win_odds"] = d.win_odds.fillna(d.win_odds.max())
    d["p_model"] = model_probs(d, sigma, np.random.default_rng(RANDOM_SEED))
    d["p_model"] /= d.groupby("race_id").p_model.transform("sum")
    d["p_market"] = (1 / d.win_odds) / d.groupby("race_id").win_odds.transform(lambda o: (1 / o).sum())  # remove the bookmaker margin
    return d, sigma


def picks(d, col):
    rng = np.random.default_rng(RANDOM_SEED)  # same tie-breaking as metrics.race_metrics
    d = d.assign(_tb=rng.random(len(d))).sort_values(["race_id", col, "_tb"], ascending=[True, False, True])
    return d.groupby("race_id", sort=False).head(1).set_index("race_id")


def roi_ci(top, n_boot=2000):
    gain = (top.won * top.win_odds - 1).to_numpy()
    idx = np.random.default_rng(RANDOM_SEED).integers(0, len(gain), (n_boot, len(gain)))
    return [round(float(v), 3) for v in np.percentile(gain[idx].mean(axis=1), [2.5, 97.5])]


def scores(d, prob, pick_col):
    w = d[d.won == 1]
    top = picks(d, pick_col)
    return {"winner_hit": float(top.won.mean()), "top3_hit": float((top.finish_pos <= 3).mean()),
            "log_loss": float(-np.log(w[prob]).mean()),
            "brier": float(((d[prob] - d.won) ** 2).groupby(d.race_id).sum().mean()),
            "roi_flat_bet": float((top.won * top.win_odds - 1).mean()), "roi_ci95": roi_ci(top)}  # 1 unit on the top pick at final odds


def combine(d, a, b):
    z = a * np.log(d.p_market) + b * np.log(d.p_model)
    e = np.exp(z - z.groupby(d.race_id).transform("max"))
    return e / e.groupby(d.race_id).transform("sum")


def fit_blend(val):
    best = (np.inf, 1.0, 0.0)
    for a in np.arange(0.6, 1.41, 0.05):
        for b in np.arange(0.0, 0.81, 0.05):
            ll = -np.log(combine(val, a, b)[val.won == 1]).mean()
            if ll < best[0]:
                best = (ll, round(a, 2), round(b, 2))
    return best[1], best[2]


def value_bets(d, edge):
    b = d[d.p_model > edge * d.p_market]  # model sees value the market missed
    return {"edge": edge, "bets": int(len(b)), "win_rate": float(b.won.mean()) if len(b) else None,
            "roi": float((b.won * b.win_odds).sum() / len(b) - 1) if len(b) else None}


def calibration(d, col, bins):
    c = pd.cut(d[col], bins)
    g = d.groupby(c, observed=True).agg(p=(col, "mean"), obs=("won", "mean"), n=("won", "size"))
    return g[g.n >= 30]


def figure(d, res):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    labels = ["Random", "LSTM (ours)", "Betting market"]
    win = [res["random_winner_hit"], res["model"]["winner_hit"], res["market"]["winner_hit"]]
    top3 = [res["random_top3_hit"], res["model"]["top3_hit"], res["market"]["top3_hit"]]
    x = np.arange(3)
    ax.bar(x - 0.18, win, 0.34, color=[MUTED, COLORS[0], COLORS[1]], label="winner hit")
    ax.bar(x + 0.18, top3, 0.34, color=[MUTED, COLORS[0], COLORS[1]], alpha=0.45, label="pick finishes top 3")
    for xi, v in zip(x - 0.18, win):
        ax.text(xi, v + 0.01, f"{v:.1%}", ha="center", fontsize=9, color=TEXT_2)
    for xi, v in zip(x + 0.18, top3):
        ax.text(xi, v + 0.01, f"{v:.1%}", ha="center", fontsize=9, color=TEXT_2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Top pick: wins / finishes top 3 (test 2025/26)")
    ax.legend(loc="upper left")
    ax = axes[1]
    bins = [0, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 1]
    for col, c, name in [("p_model", COLORS[0], "LSTM (ours)"), ("p_market", COLORS[1], "Betting market")]:
        g = calibration(d, col, bins)
        ax.plot(g.p, g.obs, "-o", color=c, label=name, markersize=5)
    ax.plot([0, 0.5], [0, 0.5], color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.36, 0.33, "perfect calibration", color=TEXT_2, fontsize=8, rotation=35)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("predicted P(win)")
    ax.set_ylabel("observed win rate")
    ax.set_title("Calibration of win probabilities")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "market_vs_model.png", dpi=170)
    plt.close(fig)


def main():
    val, _ = race_table("val")
    test, sigma = race_table("test")
    a, b = fit_blend(val)
    test["p_blend"] = combine(test, a, b)
    fav = picks(test, "mkt_score")
    mod = picks(test, "pred_pi").reindex(fav.index)
    agree = (fav.index == mod.index) & (fav.horse_code.values == mod.horse_code.values)
    res = {"races": int(test.race_id.nunique()), "sigma": round(sigma, 3), "takeout": round(float(1 - 1 / test.groupby("race_id").win_odds.apply(lambda o: (1 / o).sum()).mean()), 3),
           "random_winner_hit": float((1 / test.groupby("race_id").size()).mean()),
           "random_top3_hit": float((3 / test.groupby("race_id").size()).mean()),
           "model": scores(test, "p_model", "pred_pi"), "market": scores(test, "p_market", "mkt_score"),
           "blend": {"a_market": a, "b_model": b, **scores(test, "p_blend", "p_blend")},
           "agreement": {"share_same_pick": float(agree.mean()),
                         "hit_when_agree": float(fav.won[agree].mean()),
                         "model_hit_when_disagree": float(mod.won[~agree].mean()),
                         "market_hit_when_disagree": float(fav.won[~agree].mean())},
           "value_bets": [value_bets(test, e) for e in (1.0, 1.25, 1.5, 2.0)]}
    OUT.write_text(json.dumps(res, indent=2))
    figure(test, res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
