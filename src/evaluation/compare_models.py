import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, METRICS_DIR
from src.evaluation.evaluate import LEADERBOARD
from src.plot_style import COLORS, MUTED, TEXT_2, apply_style

FAMILY_COLOR = {"naive": COLORS[3], "classical": COLORS[0], "deep": COLORS[2],
                "foundation": COLORS[1], "fine-tuned": COLORS[6], "ensemble": COLORS[4]}


def to_markdown(lb: pd.DataFrame) -> str:
    cols = ["model", "family", "split", "mae", "rmse", "pearson", "winner_hit", "top3_hit",
            "top3_overlap", "spearman", "ndcg3"]
    t = lb[cols].copy()
    for c in cols[3:]:
        t[c] = t[c].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy())


def main(split: str = "test") -> None:
    apply_style()
    lb = pd.read_csv(LEADERBOARD)
    lb = lb.sort_values(["split", "winner_hit"], ascending=[False, False])
    (METRICS_DIR / "leaderboard.md").write_text(to_markdown(lb[lb.split == "test"]) + "\n\n"
                                                + to_markdown(lb[lb.split == "val"]) + "\n")

    s = lb[lb.split == split]
    ref = s[s.family == "reference"]
    models = s[(s.family != "reference") & (s.model != "prior_only")].sort_values("winner_hit")
    random_hit = s.random_winner.mean()

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(models) + 1.8), sharey=True)
    for ax, metric, title in [(axes[0], "winner_hit", "Winner hit-rate (predicted #1 wins)"),
                              (axes[1], "spearman", "Spearman: predicted vs actual order")]:
        y = np.arange(len(models))
        ax.barh(y, models[metric], height=0.6,
                color=[FAMILY_COLOR.get(f, MUTED) for f in models.family])
        for yi, v in zip(y, models[metric]):
            ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
        if metric == "winner_hit":
            ax.axvline(random_hit, color=MUTED, linestyle="--", linewidth=1)
            ax.text(random_hit, len(models) - 0.25, " random", color=TEXT_2, fontsize=8)
        if len(ref):
            v = ref[metric].iloc[0]
            ax.axvline(v, color=COLORS[7], linestyle=":", linewidth=1.5)
            ax.text(v, len(models) - 0.25, " betting market", color=TEXT_2, fontsize=8)
        ax.set_ylim(-0.6, len(models) + 0.1)
        ax.set_yticks(y, models.model)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, max(models[metric].max(), ref[metric].max() if len(ref) else 0) * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for f, c in FAMILY_COLOR.items()
               if f in set(models.family)]
    fig.legend(handles, [f for f in FAMILY_COLOR if f in set(models.family)],
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"Model comparison - {split} season 2025/26" if split == "test" else f"Model comparison - {split}",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)
    print((METRICS_DIR / "leaderboard.md").read_text())


if __name__ == "__main__":
    main()
