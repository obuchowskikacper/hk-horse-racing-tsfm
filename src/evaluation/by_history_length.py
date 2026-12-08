import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, METRICS_DIR, PRED_DIR
from src.evaluation.evaluate import load_features
from src.plot_style import COLORS, apply_style

BINS = [0, 5, 15, 1000]
LABELS = ["1-5 starts", "6-15 starts", "16+ starts"]
SHOW = ["naive_ewm", "xgb_full", "lstm_full", "chronos2_full", "chronos2_ft_full", "timestral_full", "tirex2_history"]


def main() -> None:
    df = load_features()
    t = df[(df.split == "test") & (df.has_history == 1) & df.pi.notna()][["race_id", "horse_code", "pi", "n_prev_valid"]]
    t["group"] = pd.cut(t.n_prev_valid, BINS, labels=LABELS)
    rows = []
    for f in sorted(PRED_DIR.glob("*.parquet")):
        if f.stem in ("market_odds", "prior_only"):
            continue
        p = pd.read_parquet(f)
        m = t.merge(p[p.split == "test"][["race_id", "horse_code", "pred_pi"]], on=["race_id", "horse_code"])
        if m.empty:
            continue
        g = m.assign(err=(m.pred_pi - m.pi).abs()).groupby("group", observed=True).err.agg(["mean", "size"])
        for grp, r in g.iterrows():
            rows.append({"model": f.stem, "group": grp, "mae": r["mean"], "n": int(r["size"])})
    res = pd.DataFrame(rows)
    res.to_csv(METRICS_DIR / "mae_by_history_length.csv", index=False)
    wide = res.pivot(index="model", columns="group", values="mae")[LABELS]
    print(wide.sort_values(LABELS[0]).round(3).to_string())

    apply_style()
    show = [m for m in SHOW if m in wide.index]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(LABELS))
    w = 0.8 / len(show)
    for i, m in enumerate(show):
        ax.bar(x + (i - (len(show) - 1) / 2) * w, wide.loc[m], width=w * 0.9, color=COLORS[i % len(COLORS)], label=m)
    ax.set_xticks(x, [f"{lab}\n(n={res[res.group == lab].n.iloc[0]})" for lab in LABELS])
    ax.set_ylabel("MAE of PI forecast (lower = better)")
    ax.set_ylim(wide.loc[show].min().min() * 0.9, wide.loc[show].max().max() * 1.03)
    ax.set_title("Forecast error by length of the horse's history (test 2025/26)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mae_by_history_length.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
