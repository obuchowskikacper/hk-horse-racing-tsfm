import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DB_PATH, FIG_DIR, METRICS_DIR, PROCESSED_DIR
from src.plot_style import COLORS, MUTED, TEXT_2, apply_style


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def main() -> None:
    apply_style()
    with sqlite3.connect(DB_PATH) as con:
        races = pd.read_sql("SELECT r.*, m.season FROM races r JOIN meetings m USING (meeting_id)", con)
    df = pd.read_parquet(PROCESSED_DIR / "runs_features.parquet")
    fin = df[df.pi.notna()]
    summary = {}

    t = races.groupby(["season", "venue"]).size().unstack(fill_value=0)[["ST", "HV"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(t))
    for i, (v, label) in enumerate([("ST", "Sha Tin"), ("HV", "Happy Valley")]):
        ax.bar(x + (i - 0.5) * 0.38, t[v], width=0.36, color=COLORS[i], label=label)
    ax.set_xticks(x, t.index)
    ax.set_ylabel("races")
    ax.set_title("Races per season (2019/20 and 2025/26 partial)")
    ax.legend()
    save(fig, "eda_01_races_per_season.png")

    n = df.groupby("horse_code").size()
    summary["horses"] = int(n.size)
    summary["starts_per_horse_median"] = float(n.median())
    summary["starts_per_horse_p90"] = float(n.quantile(0.9))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(n, bins=np.arange(1, n.max() + 2) - 0.5, color=COLORS[0], edgecolor="white", linewidth=0.5)
    ax.axvline(n.median(), color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(n.median() + 1, ax.get_ylim()[1] * 0.9, f"median {n.median():.0f} starts", color=TEXT_2)
    ax.set_xlabel("starts per horse (= length of its time series)")
    ax.set_ylabel("horses")
    ax.set_title("Per-horse series are short")
    save(fig, "eda_02_series_length.png")

    w = races.dropna(subset=["winner_time"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, s in enumerate(["TURF", "AWT"]):
        d = w[w.surface == s]
        jitter = np.random.default_rng(0).uniform(-12, 12, len(d))
        ax.scatter(d.distance + jitter + (i * 25 - 12), d.winner_time, s=8, alpha=0.35,
                   color=COLORS[i], label="turf" if s == "TURF" else "all-weather", linewidths=0)
    ax.set_xlabel("distance [m]")
    ax.set_ylabel("winning time [s]")
    ax.set_title("Raw times depend on distance and surface")
    leg = ax.legend(markerscale=2)
    handles = leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles
    for h in handles:
        h.set_alpha(1)
    save(fig, "eda_03_time_vs_distance.png")

    order = fin.groupby("race_class").agg(pi=("pi", "mean"), n=("pi", "size"),
                                         lvl=("class_level", "first")).sort_values("lvl")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(order)), order.pi, color=COLORS[0], width=0.6)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(range(len(order)), order.index, rotation=35, ha="right")
    ax.set_ylabel("mean performance index")
    ax.set_title("Performance index rises with race class")
    save(fig, "eda_04_pi_by_class.png")
    summary["pi_by_class"] = order.pi.round(3).to_dict()

    long = df.groupby("horse_code").size().sort_values(ascending=False).index[[0, 5, 10, 20]]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharey=True)
    for ax, h in zip(axes.ravel(), long):
        s = fin[fin.horse_code == h].sort_values("date")
        ax.plot(range(1, len(s) + 1), s.pi, color=COLORS[0], marker="o", markersize=3, linewidth=1.5)
        ax.plot(range(1, len(s) + 1), s.pi.ewm(alpha=0.3).mean(), color=COLORS[1], linewidth=1.5)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"horse {h} ({len(s)} starts)", fontsize=10)
    axes[1, 0].set_xlabel("start number")
    axes[1, 1].set_xlabel("start number")
    axes[0, 0].set_ylabel("PI")
    axes[1, 0].set_ylabel("PI")
    fig.legend(["PI per start", "EWM trend"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("")
    save(fig, "eda_05_example_series.png")

    lags = range(1, 11)
    g = fin.sort_values("date").groupby("horse_code").pi
    ac = [fin.pi.corr(g.shift(k)) for k in lags]
    summary["pi_autocorr"] = {f"lag{k}": round(float(v), 3) for k, v in zip(lags, ac)}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(list(lags), ac, color=COLORS[0], width=0.6)
    for k, v in zip(lags, ac):
        ax.text(k, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT_2)
    ax.set_xticks(list(lags))
    ax.set_xlabel("lag k (starts back)")
    ax.set_ylabel("corr(PI_t, PI_t-k)")
    ax.set_title("Past form carries signal, but each start is noisy")
    save(fig, "eda_06_autocorrelation.png")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (v, label) in enumerate([("ST", "Sha Tin"), ("HV", "Happy Valley")]):
        d = df[(df.venue == v) & (df.surface == "TURF") & df.draw.between(1, 14)]
        r = d.groupby("draw").won.mean()
        ax.plot(r.index, r.values * 100, marker="o", markersize=5, color=COLORS[i], label=label)
    ax.set_xticks(range(1, 15))
    ax.set_xlabel("barrier draw")
    ax.set_ylabel("win rate [%]")
    ax.set_title("Inside draws win more often (turf)")
    ax.legend()
    save(fig, "eda_07_draw_bias.png")

    summary["runs"] = int(len(df))
    summary["races"] = int(df.race_id.nunique())
    summary["field_size_mean"] = float(races.field_size.mean())
    (METRICS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
