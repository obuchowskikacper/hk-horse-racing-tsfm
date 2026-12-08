import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, METRICS_DIR, PRED_DIR, RANDOM_SEED, RESULTS_DIR
from src.evaluation.bootstrap import N_BOOT, per_race
from src.evaluation.evaluate import LEADERBOARD, load_features
from src.plot_style import COLORS, MUTED, TEXT_2, apply_style

LONG_RUN = "chronos2_fullft_full_long"  # run folder of the long fine-tuning
SHORT_RUN = "chronos2_fullft_full_final"  # earlier 300-step run, same recipe
MODELS = [("chronos2_full", "Chronos-2 zero-shot", MUTED), ("chronos2_ft_full", "Chronos-2 FT, 300 steps", COLORS[1]),
          ("chronos2_ft_full_long", "Chronos-2 FT, long", COLORS[6]), ("lstm_full", "LSTM", COLORS[2])]
PAIRS = [("chronos2_ft_full_long", "chronos2_ft_full"), ("chronos2_ft_full_long", "chronos2_full"),
         ("chronos2_ft_full_long", "lstm_full")]


def race_tables(df):
    test = df[df.split == "test"]
    keys = test[["race_id", "horse_code", "finish_pos", "field_size"]]
    races = np.sort(test.race_id.unique())
    out = {}
    for name, _, _ in MODELS:
        p = pd.read_parquet(PRED_DIR / f"{name}.parquet")
        p = p[p.split == "test"][["race_id", "horse_code", "pred_pi"]]
        tab = per_race(keys, p).reindex(races)
        h = test[test.has_history == 1]  # MAE only where the model forecasts (as in the leaderboard)
        m = h[["race_id", "horse_code", "pi"]].merge(p, on=["race_id", "horse_code"]).dropna()
        tab["abs_err"] = (m.pred_pi - m.pi).abs().groupby(m.race_id).sum().reindex(races)  # summed per race
        tab["n_err"] = m.groupby("race_id").size().reindex(races)
        out[name] = tab
    return races, out


def boot_stats(tab, idx):
    w = tab.winner_hit.to_numpy()[idx].mean(axis=1)
    s = np.nanmean(tab.spearman.to_numpy()[idx], axis=1)
    e = np.nansum(tab.abs_err.to_numpy()[idx], axis=1) / np.nansum(tab.n_err.to_numpy()[idx], axis=1)  # MAE
    return {"winner_hit": w, "spearman": s, "mae": e}


def main():
    df = load_features()
    lb = pd.read_csv(LEADERBOARD)
    lb = lb[lb.split == "test"].set_index("model")
    races, tabs = race_tables(df)
    idx = np.random.default_rng(RANDOM_SEED).integers(0, len(races), size=(N_BOOT, len(races)))
    boots = {name: boot_stats(tabs[name], idx) for name, _, _ in MODELS}

    test = {}
    for name, label, _ in MODELS:
        r = lb.loc[name]
        test[name] = {"label": label, "winner_hit": r.winner_hit, "top3_hit": r.top3_hit, "spearman": r.spearman,
                      "mae": r.mae, "ndcg3": r.ndcg3}
        for m in ("winner_hit", "spearman", "mae"):
            test[name][f"{m}_ci"] = [float(v) for v in np.percentile(boots[name][m], [2.5, 97.5])]
    paired = {}
    for a, b in PAIRS:
        row = {}
        for m in ("winner_hit", "spearman", "mae"):
            d = boots[a][m] - boots[b][m]
            better = (d < 0) if m == "mae" else (d > 0)  # lower MAE is better
            row[m] = {"diff": float(lb.loc[a, m] - lb.loc[b, m]), "ci": [float(v) for v in np.percentile(d, [2.5, 97.5])],
                      "p_better": float(better.mean())}
        paired[f"{a}_vs_{b}"] = row

    curves = json.loads((METRICS_DIR / "finetune_val_curves.json").read_text())
    fit_path = RESULTS_DIR / "checkpoints" / LONG_RUN / "fit_summary.json"
    if fit_path.exists():  # checkpoint folder exists only after training
        fit = json.loads(fit_path.read_text())
        curves[LONG_RUN] = {str(k): v for k, v in fit["val_curve"].items()}
        (METRICS_DIR / "finetune_val_curves.json").write_text(json.dumps(curves, indent=1))
    else:
        fit = json.loads((METRICS_DIR / "finetune_long.json").read_text())["long_run"]
    val = pd.read_csv(LEADERBOARD)
    val = val[val.split == "val"].set_index("model")
    out = {"long_run": {k: fit[k] for k in ("train_seconds", "train_horses", "best_val_loss", "best_step")},
           "short_run_best_val_loss": min(curves[SHORT_RUN].values()),
           "val": {n: {"winner_hit": val.loc[n, "winner_hit"], "spearman": val.loc[n, "spearman"], "mae": val.loc[n, "mae"]}
                   for n in ("chronos2_ft_full", "chronos2_ft_full_long", "lstm_full") if n in val.index},
           "test": test, "paired": paired}
    (METRICS_DIR / "finetune_long.json").write_text(json.dumps(out, indent=1))
    figure(curves, test, fit["best_step"])
    print(json.dumps(out, indent=1))


def figure(curves, test, best_step):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    for key, label, c in [(SHORT_RUN, "300 steps", COLORS[1]), (LONG_RUN, "up to 2000 steps, early stop", COLORS[6])]:
        cv = curves[key]
        ax.plot([int(k) for k in cv], list(cv.values()), "-o", color=c, label=label, markersize=5)
    best = curves[LONG_RUN][str(best_step)]
    ax.plot([best_step], [best], "o", markersize=13, markerfacecolor="none", markeredgecolor=COLORS[6])
    ax.annotate(f"best: step {best_step}", (best_step, best), xytext=(12, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("training step (batch 256)")
    ax.set_ylabel("validation loss")
    ax.set_title("Full fine-tuning: validation loss")
    ax.legend()
    for ax, m, title, fmt in [(axes[1], "winner_hit", "Test: winner hit-rate", "{:.1%}"),
                              (axes[2], "spearman", "Test: Spearman", "{:.3f}")]:
        for i, (name, label, c) in enumerate(MODELS):  # dots with 95% bootstrap interval, axis not from zero
            v, (lo, hi) = test[name][m], test[name][f"{m}_ci"]
            ax.plot([lo, hi], [i, i], color=c, linewidth=2, alpha=0.5)
            ax.plot([v], [i], "o", color=c, markersize=8)
            ax.text(hi, i, "  " + fmt.format(v), fontsize=8, color=TEXT_2, va="center")
        ax.set_yticks(range(len(MODELS)), [lab for _, lab, _ in MODELS] if m == "winner_hit" else [])
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        lo_all = min(test[n][f"{m}_ci"][0] for n, _, _ in MODELS)
        hi_all = max(test[n][f"{m}_ci"][1] for n, _, _ in MODELS)
        ax.set_xlim(lo_all - 0.1 * (hi_all - lo_all), hi_all + 0.22 * (hi_all - lo_all))  # room for the labels
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "finetune_long.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
