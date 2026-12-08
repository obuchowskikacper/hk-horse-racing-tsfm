import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import FIG_DIR, METRICS_DIR, RANDOM_SEED
from src.evaluation.evaluate import evaluate_model, load_features, print_results
from src.features.build_dataset import HISTORY_FEATURES, RACE_FEATURES, TARGET
from src.plot_style import COLORS, apply_style

VARIANTS = {
    "xgb_history": HISTORY_FEATURES,
    "xgb_full": HISTORY_FEATURES + RACE_FEATURES,
}
DEPTHS = [3, 5, 7]


def fit_variant(df: pd.DataFrame, features: list):
    rows = (df.has_history == 1) & df[TARGET].notna()
    tr = df[rows & (df.split == "train")]
    va = df[rows & (df.split == "val")]
    best = None
    for depth in DEPTHS:
        model = xgb.XGBRegressor(
            n_estimators=3000, learning_rate=0.03, max_depth=depth, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, objective="reg:squarederror",
            eval_metric="mae", early_stopping_rounds=100, random_state=RANDOM_SEED, n_jobs=-1)
        model.fit(tr[features], tr[TARGET], eval_set=[(va[features], va[TARGET])], verbose=False)
        score = model.best_score
        print(f"  depth={depth}: val MAE={score:.4f} @ {model.best_iteration} trees")
        if best is None or score < best[0]:
            best = (score, depth, model)
    return best


def plot_importance(model, features, name):
    apply_style()
    gain = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(features).fillna(0)
    top = gain.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values / top.values.sum(), color=COLORS[0], height=0.6)
    ax.set_xlabel("share of total gain (top 15)")
    ax.set_title(f"{name}: feature importance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load_features()
    results, params = [], {}
    for name, feats in VARIANTS.items():
        print(f"{name} ({len(feats)} features)")
        score, depth, model = fit_variant(df, feats)
        pred = pd.Series(model.predict(df[feats]), index=df.index)
        results.append(evaluate_model(name, df, pred, family="classical",
                                      notes=f"depth={depth}, trees={model.best_iteration}"))
        params[name] = {"features": feats, "max_depth": depth, "best_iteration": model.best_iteration,
                        "val_mae_early_stop": score}
        plot_importance(model, feats, name)
    (METRICS_DIR / "xgboost_params.json").write_text(json.dumps(params, indent=2, default=float))
    print_results(pd.concat(results))


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    main()
