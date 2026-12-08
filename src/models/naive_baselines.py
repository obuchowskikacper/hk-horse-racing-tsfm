import numpy as np
import pandas as pd

from src.evaluation.evaluate import evaluate_model, load_features, print_results

BASELINES = {
    "naive_last_value": "pi_lag1",
    "naive_mean_last3": "pi_mean3",
    "naive_ewm": "pi_ewm",
    "naive_mean_all": "pi_mean_all",
}


def main() -> None:
    df = load_features()
    results = []
    for name, col in BASELINES.items():
        results.append(evaluate_model(name, df, df[col], family="naive"))
    results.append(evaluate_model("prior_only", df, pd.Series(np.nan, index=df.index), family="naive",
                                  notes="every runner gets the debutant prior -> random order"))
    mk = df.assign(has_history=1)
    results.append(evaluate_model("market_odds", mk, -np.log(mk.win_odds), family="reference", point=False,
                                  notes="final win odds; reference only, not a forecasting model"))
    print_results(pd.concat(results))


if __name__ == "__main__":
    main()
