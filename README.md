# Horse race predictor: time-series foundation models vs classical models

Machine Learning course project (Wrocław University of Science and Technology, 2026/27).
**Team:** Kacper Obuchowski, Paweł Ćwikowski · **Instructor:** Mateusz Gabor

We predict the finishing order of Hong Kong (HKJC) horse races. Every horse's career is treated as a
time series, and pretrained **time-series foundation models** (Timestral, TimesFM‑3, Chronos‑2, TiRex‑2),
used zero-shot and fine-tuned, are compared with classical models (XGBoost, RNN, LSTM, Temporal CNN),
naive baselines and the betting market. The best model powers a small **app** (Streamlit) and was
tested live on the **Wrocław-Partynice meeting of 11 November 2026**.

Report: [`report/report.pdf`](report/report.pdf) · stage-by-stage log: [`PROGRESS.md`](PROGRESS.md)

## Main results (test season 2025/26, 750 races, never used for training or tuning)

| Model | Winner hit | Top‑3 hit | Spearman | MAE (PI) |
|---|---|---|---|---|
| Random pick | 8.1% | 24.4% | 0.00 | – |
| Naive: exponentially weighted mean | 16.5% | 40.9% | 0.318 | 0.607 |
| XGBoost (history + covariates) | 20.5% | 48.3% | 0.376 | 0.587 |
| **LSTM (history + covariates)** | **23.5%** | **48.8%** | **0.401** | **0.567** |
| Best zero-shot foundation model (Chronos‑2, covariates) | 13.6% | 39.9% | 0.289 | 0.635 |
| Chronos‑2 fine-tuned (full, covariates) | 17.2% | 41.3% | 0.317 | 0.597 |
| Chronos‑2 fine-tuned longer (best of 1,200 steps) | 17.7% | 42.3% | 0.319 | 0.598 |
| *Betting market (favourite by final odds)* | *29.6%* | *59.6%* | *0.504* | – |

- Trained sequence models win; zero-shot foundation models are below simple baselines on these short,
  noisy series. Fine-tuning closes about a quarter of the gap (95% bootstrap: better than zero-shot in
  99.6–100% of resamples), mostly by learning to shrink forecasts towards a horse's level. Training four times longer
  (early stopping at step 1,200, best at 600) gives the same model: +0.5 points of winners, within noise.
- The betting market is better than every model. Our probabilities add no information to the odds
  (a fitted market + model blend gives the model weight 0), and no betting rule beats the 18.5% margin.
- **Partynice, 11.11.2026 (8 races):** a form-only LSTM trained on Hong Kong data picked **4 of 8 winners**
  (random ≈ 1.1) and its pick finished in the top 3 in 6 races; the race-programme experts' top-rated
  horses won 4.0 races in expectation.

## Problem formulation

| | |
|---|---|
| Series | one per horse, one step = one start (median 12 starts, up to ~85) |
| Target | performance index (PI): speed vs par for course × distance × going, standardised on train (0 = par) |
| Past-only covariates | finish position %, early position % (running style) |
| Known-future covariates | distance, surface, venue, going, class, draw, weight, days since last start, jockey/trainer form |
| Forecast | PI of the next start (horizon 1); runners are ranked by it |
| Splits | train 2020‑01 → 2024‑08 · validation 2024/25 · test 2025/26 (chronological) |
| Metrics | MAE of PI; winner hit, top‑3 hit, Spearman, NDCG@3 per race; 95% bootstrap intervals over races |

## Repository structure

```
├── run_all.py                  pipeline without PyTorch (data → features → baselines → evaluation → Partynice)
├── requirements*.txt           core / deep-learning + foundation models / app only
├── data/
│   ├── raw/                    HKJC results 2020–2026 (543 meeting CSVs, zipped)
│   ├── hk_racing.db            SQLite: meetings, races, horses, runs
│   ├── processed/              runs_features.parquet, sequences.npz
│   ├── examples/               example race for the app
│   └── partynice/              programme + results of 11.11.2026 (raw) and the parsed meeting
├── src/
│   ├── config.py, plot_style.py, eda.py
│   ├── data/                   download_raw.py, build_database.py, schema.sql
│   ├── features/               build_dataset.py (PI + covariates), sequences.py (per-horse windows)
│   ├── models/                 one file per model + fine-tuning (finetune_chronos2/timestral/timesfm3.py), ensemble.py
│   ├── evaluation/             metrics, leaderboard, bootstrap, history length, market comparison, figures
│   ├── experiments/            finetune_plan.py (all fine-tuning runs), xgb_depth_vs_history.py
│   ├── partynice/              parse.py, form_features.py, transfer_model.py, predict.py
│   └── app/                    predict_race.py (engine + CLI), numpy_lstm.py, ui.py (Streamlit), launcher.py
├── packaging/build_app.py      stand-alone app (PyInstaller)
├── results/                    figures/, metrics/, predictions/, checkpoints/, partynice/, app/
├── report/                     LaTeX source + PDF
└── docs/                       progress updates for the instructor (Polish)
```

## How to run

Python 3.10–3.12. Run every command from the repository folder.

```bash
pip install -r requirements.txt
python run_all.py              # data → database → features → baselines → XGBoost → evaluation → Partynice (~2 min)
python run_all.py --from 3     # only models and evaluation
```

Deep and foundation models need PyTorch (≥ 2.4, CPU is enough):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dl.txt
python -m src.models.lstm_model                  # also rnn_model, tcn_model (minutes on CPU)
python -m src.models.chronos2_model              # also timestral_model, timesfm3_model, tirex2_model (zero-shot)
python -m src.experiments.finetune_plan --only chronos2 chronos2_final ensemble   # Chronos-2 fine-tuning + ensembles (~2.5 h, 2-core CPU)
python -m src.experiments.finetune_plan --only chronos2_long                       # longer full fine-tuning, early stopping (~2.5 h)
python -m src.experiments.finetune_plan --only timestral timesfm3                  # optional: Timestral / TimesFM-3 fine-tuning (1-3 h each)
python -m src.partynice.transfer_model           # form-only LSTM for the Partynice test (20 s)
python -m src.evaluation.compare_models          # leaderboard + figure
```

Foundation-model weights are downloaded from Hugging Face on first use. Add `--limit 50` to a
foundation-model script for a quick smoke test.

## App

```bash
pip install -r requirements-app.txt
streamlit run src/app/ui.py
```

Tabs: **Predict a new race** (conditions + runners → ranking, P(win), P(top‑3) from 20,000 simulated races),
**Replay a past race** (any test-season race next to its real result), **Partynice 11.11** (live test),
**Results** (all models, fine-tuning runs, betting market) and **How it works**. The LSTMs run in plain NumPy,
so the app needs no PyTorch. Put a photo at `assets/partynice_2026-11-11.jpg` to show it in the Partynice tab.

Command line: `python -m src.app.predict_race --race-id 2026-07-12_ST_05` (replay) or
`python -m src.app.predict_race --date 2026-11-22 --venue ST --distance 1200 --surface TURF --going GOOD --race-class "Class 4" --runners data/examples/example_race.csv`.

Stand-alone app (no Python on the target machine): `pip install pyinstaller` and `python packaging/build_app.py`,
then share `dist/HKRacePredictor/`. Build on the target operating system (PyInstaller cannot cross-compile).

## Data and licences

- HKJC race results 1 Jan 2020 – 15 Jul 2026 from the public MIT-licensed dump
  [Ashkku0909/hkjc-racing-ml](https://github.com/Ashkku0909/hkjc-racing-ml), pinned to commit `7d4d495`.
- Partynice programme and results of 11.11.2026 from [torpartynice.pl](https://torpartynice.pl) (public pages),
  kept in `data/partynice/raw/` for reproducibility.
- Models: `amazon/chronos-2`, `google/timesfm-3.0-pytorch` (non-commercial licence), `mistralai/Timestral-209M`,
  `NX-AI/TiRex-2`, used for research only.
- Code: MIT licence (see `LICENSE`).

## Troubleshooting

- `ModuleNotFoundError`: install the requirements with the same Python you run.
- macOS, `libxgboost.dylib could not be loaded`: XGBoost needs OpenMP. Apple Silicon: `brew install libomp`.
  Intel Mac: link the libomp shipped with scikit-learn and keep XGBoost below 3.1:
  ```bash
  SK=$(python3 -c "import sklearn, os; print(os.path.join(os.path.dirname(sklearn.__file__), '.dylibs', 'libomp.dylib'))")
  sudo mkdir -p /usr/local/opt/libomp/lib && sudo ln -sf "$SK" /usr/local/opt/libomp/lib/libomp.dylib
  python3 -m pip install "xgboost==3.0.5"
  ```
- PyTorch ≥ 2.4 has no builds for Intel Macs: train the deep / foundation models on Windows, Linux or Colab.
  The app and `run_all.py` work everywhere.
