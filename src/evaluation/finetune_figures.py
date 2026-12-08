import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIG_DIR, METRICS_DIR
from src.evaluation.evaluate import LEADERBOARD
from src.plot_style import COLORS, MUTED, TEXT_2, apply_style


def main():
    apply_style()
    sw = pd.read_csv(METRICS_DIR / "finetune_sweeps.csv").set_index("run")
    lb = pd.read_csv(LEADERBOARD)
    lb = lb[lb.split == "test"].set_index("model")
    curves = json.loads((METRICS_DIR / "finetune_val_curves.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    ax = axes[0]
    runs = [("LoRA, lr 5e-5", "chronos2_lora_history_lr5e-05_b128_s300"), ("LoRA, lr 2e-4", "chronos2_lora_history_lr0.0002_b128_s300"),
            ("LoRA, lr 1e-3", "chronos2_lora_history_lr0.001_b128_s300"), ("full FT, lr 1e-5", "chronos2_full_history_lr1e-05_b128_s300")]
    vals = [lb.loc["chronos2_history", "spearman"]] + [sw.loc[r, "test_spearman"] for _, r in runs]
    names = ["zero-shot"] + [n for n, _ in runs]
    for i, v in enumerate(vals):  # dots, not bars: the axis does not start at zero
        ax.plot([i], [v], "o", color=MUTED if i == 0 else COLORS[6], markersize=9)
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8, color=TEXT_2)
    ax.axhline(lb.loc["lstm_full", "spearman"], color=COLORS[2], linestyle="--", linewidth=1.2)
    ax.text(len(vals) - 0.5, lb.loc["lstm_full", "spearman"] + 0.004, "LSTM", color=TEXT_2, fontsize=8, ha="right")
    ax.set_xticks(range(len(vals)), names, rotation=20, ha="right")
    ax.set_xlim(-0.5, len(vals) - 0.5)
    ax.set_ylim(0.2, 0.43)
    ax.set_title("Recipe (history only): test Spearman")

    ax = axes[1]
    fr = [0, 10, 25, 50, 100]
    keys = ["chronos2_lora_history_lr0.001_b128_s300_frac10", "chronos2_lora_history_lr0.001_b128_s300_frac25",
            "chronos2_lora_history_lr0.001_b128_s300_frac50", "chronos2_lora_history_lr0.001_b128_s300"]
    sp = [lb.loc["chronos2_history", "spearman"]] + [sw.loc[k, "test_spearman"] for k in keys]
    ax.plot(fr, sp, "-o", color=COLORS[6], markersize=6)
    for x, v in zip(fr, sp):
        ax.text(x + (4 if x == 0 else 0), v + 0.008, f"{v:.3f}", ha="center", fontsize=8, color=TEXT_2)
    ax.axhline(lb.loc["lstm_full", "spearman"], color=COLORS[2], linestyle="--", linewidth=1.2)
    ax.text(100, lb.loc["lstm_full", "spearman"] + 0.004, "LSTM", color=TEXT_2, fontsize=8, ha="right")
    ax.set_xticks(fr, ["0", "10%", "25%", "50%", "100%"])
    ax.set_xlabel("share of training horses used for fine-tuning")
    ax.set_ylim(0.2, 0.43)
    ax.set_title("How much data is needed (LoRA)")

    ax = axes[2]
    for name, key, c in [("LoRA (rank 8)", "chronos2_lora_full_lr5e-05_b256_s300", COLORS[0]),
                         ("full fine-tuning", "chronos2_fullft_full_final", COLORS[1])]:
        cv = curves[key]
        ax.plot([int(k) for k in cv], list(cv.values()), "-o", color=c, label=name, markersize=5)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss")
    ax.set_title("With covariates: LoRA vs full")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "finetune_summary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
