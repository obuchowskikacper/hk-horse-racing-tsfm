# Project progress log

**Project:** Hong Kong horse-race predictor: time-series foundation models vs classical models
**Course:** Machine Learning, semester VII
**Models in scope:** Timestral (Mistral AI, Oct 2026), TimesFM‑3 (Google, Aug 2026),
Chronos‑2 (Amazon, added Nov 2026 at the instructor's suggestion), TiRex‑2 (NX‑AI, 2026)
vs XGBoost, RNN, LSTM, Temporal CNN; fine-tuning (Chronos‑2) and ensembles

Each update lists what was added since the previous one. Numbers come from
`results/metrics/`; figures are in `results/figures/`.

---

## Update 1 (21 Oct 2026): stages 0–3, data → first baselines

### Stage 0: Project setup
- Python project with one file per model (`src/models/`), shared configuration
  (`src/config.py`), shared evaluation (`src/evaluation/`) and a single runner (`run_all.py`).
- The whole pipeline (download → database → features → models → leaderboard) reproduces
  in about 1 minute on a laptop CPU.

### Stage 1: Data acquisition and database
- **Source:** HKJC race results 2020‑01‑01 → 2026‑07‑15 (one CSV per meeting) from a public
  MIT-licensed dump, pinned to a fixed commit for reproducibility.
- **Database** `data/hk_racing.db` (SQLite, normalised): `meetings` (543), `races` (5,174),
  `horses` (4,251), `runs` (62,914).
- **Cleaning** (logged in `results/metrics/data_cleaning_log.json`):
  - 942 withdrawn horses (WV/WX codes) removed: they never started.
  - 118 non-finishers (pulled up, unseated, fell, DNF, …) kept with a status but no time.
  - Dead heats parsed (306 rows), course string split into surface + rail, going normalised.
  - One mislabelled race number in the source (two races numbered "1" on 2026‑04‑19) fixed.

### Stage 2: From races to time series
- **Target: performance index (PI).** Raw times cannot be compared across distances,
  surfaces and ground conditions (`eda_03_time_vs_distance.png`). We fit a par-speed model
  `speed ~ course(venue × surface × distance) + going` on the training period only
  (R² = 0.73) and standardise the residual. PI = 0 means par; positive means faster.
- **Sanity check:** mean PI increases with race class, from −0.52 (Griffin) and −0.41
  (Class 5) to +1.0 (Class 1 / Group races) (`eda_04_pi_by_class.png`), so the index measures ability.
- **Series view:** one series per horse; one step = one start. Series are short (median
  12 starts, 90th percentile 32), so global models trained across horses are needed
  (`eda_02_series_length.png`).
- **Forecastability:** PI autocorrelation is 0.38 at lag 1 and decays slowly
  (0.22 at lag 10). Past form carries signal, but single runs are noisy (`eda_06_autocorrelation.png`).
- **Covariates** split the way the foundation models expect them:
  *known-future* (distance, surface, going, class, draw, weights, rest days, jockey/trainer
  form computed only from earlier meetings) and *past-only* (finish %, early position %, sectionals).
  A clear draw bias is visible, strongest at Happy Valley (`eda_07_draw_bias.png`).
- **Splits:** train 2020‑01 → 2024‑07 (3,627 races), validation 2024/25 (797 races),
  test 2025/26 (750 races). All statistics (PI par model, debutant prior, jockey form)
  use only data available before each race.

### Stage 3: Evaluation protocol and first baselines
- **Protocol:** each model forecasts the next-start PI; runners are ranked by it.
  Horses with no history get one shared prior, so all models are scored on the same
  runners. Point metrics: MAE, RMSE, Pearson. Race metrics: winner hit-rate, top‑3 hit,
  top‑3 overlap, Spearman, NDCG@3.
- **Baselines:** naive forecasts (last value, mean of last 3, EWM, mean of all) and XGBoost
  in two variants: history only (univariate-style) and history + race covariates.
- **Results, test season 2025/26** (750 races; random pick wins 8.1%):

| Model | MAE ↓ | Winner hit ↑ | Top‑3 hit ↑ | Spearman ↑ | NDCG@3 ↑ |
|---|---|---|---|---|---|
| Naive: last value | 0.730 | 13.2% | 40.3% | 0.260 | 0.336 |
| Naive: EWM | 0.607 | 16.5% | 40.9% | 0.318 | 0.354 |
| Naive: mean of all | 0.608 | 17.3% | 41.1% | 0.279 | 0.347 |
| XGBoost: history only | 0.587 | 17.3% | 44.5% | 0.349 | 0.379 |
| XGBoost: history + covariates | **0.586** | **20.7%** | **48.1%** | **0.372** | **0.395** |
| *Betting market (reference)* | – | *29.6%* | *59.6%* | *0.504* | *0.513* |

- **Observations:**
  1. Every forecaster beats random by a wide margin. XGBoost picks the winner 2.5× more
     often than chance.
  2. Race covariates barely change PI error but clearly improve ranking (Spearman
     0.349 → 0.372). Draw, jockey and class matter for *who beats whom*. This is the main
     question for the foundation models: can their covariate support use this too?
  3. Smoothed history (EWM, mean) beats last value. Single runs are noisy, which suits
     probabilistic models that average over the past.
  4. The betting market is still far ahead. It aggregates information that is not in
     the results data (trackwork, barrier trials, stable news), so it serves as the upper reference.
  5. All models score lower on the test season than on validation (also the naive ones),
     so 2025/26 looks harder or shifted. To check in stage 7.
  6. Statistical noise: with 750 test races, a hit-rate near 20% has a standard error of about
     ±1.5 pp, so gaps under ~3 pp are not conclusive. XGBoost results also move by about 1 pp
     between library versions. Spearman and NDCG average over all runners and are more stable.
     The final comparison (stage 7) will add bootstrap confidence intervals.
- Figures: `model_comparison.png`, `xgb_full_importance.png` (top features: EWM and
  recent means of PI, class, same-distance form, jockey win rate, draw).

### Extra experiment: deeper trees vs longer history (XGBoost)
- Question: can a larger `max_depth` make XGBoost use a longer history? No. Depth sets how
  complex each tree is; the history length is set by the input features. We tested both
  (`src/experiments/xgb_depth_vs_history.py`, `results/metrics/xgb_depth_vs_history.csv`):

| Variant (xgb_full, test season) | Winner hit | Spearman |
|---|---|---|
| depth 3, last 5 starts + averages (baseline) | 20.5% | 0.376 |
| depth 9 | 20.1% | 0.373 |
| depth 12 | 18.3% | 0.358 |
| depth 3, last 10 starts + mean of 10 / 20 | 20.1% | 0.368 |

- Deeper trees overfit the training seasons and get worse. A longer history adds nothing,
  because form changes over time and the career average already summarises old starts.
  Whether sequence models (RNN/LSTM/TCN, foundation models) can extract more from the full
  history is one of the questions for stages 4–5.
- (Separate run, so the baseline differs by a few tenths of a point from the main table.)

### Known limitations (to address or discuss later)
- Histories are left-censored at 2020‑01: horses already racing before then look like
  debutants at first.
- About 5% of meetings are missing in the source (e.g. 77 of ~88 in 2025/26).
- No official HKJC ratings in the data. Class + PI history act as a proxy.
- PI includes race-pace noise (a slowly run race lowers everyone's PI).

### Next update: stages 4–5
- Per-horse sequence dataset (last ≤ 32 starts + covariates), shared by RNN/LSTM/TCN and the
  foundation models.
- RNN, LSTM, Temporal CNN in PyTorch (`rnn_model.py`, `lstm_model.py`, `tcn_model.py`).
- Zero-shot TimesFM‑3, Timestral‑209M and TiRex‑2 (`timesfm3_model.py`,
  `timestral_model.py`, `tirex2_model.py`), each in two settings: target history only, and
  with past + known-future covariates.
- Fine-tuning plan (stage 6): TimesFM has an official LoRA fine-tuning example. Timestral
  open weights are plain PyTorch, so we can fine-tune them with a quantile (pinball) loss.
  The open TiRex‑2 release is zero-shot only (fine-tuning is a paid PRO feature), so it stays
  a zero-shot reference.

---

## Update 2 (8 Nov 2026): stages 4–5, deep models and zero-shot foundation models

Following the instructor's reply, Chronos‑2 (Amazon) was added to the foundation models, so
the comparison now covers **Timestral, TimesFM‑3, Chronos‑2 and TiRex‑2**.
All models (including the stage 3 baselines) were re-run in one environment (2-core Linux CPU,
Python 3.12, PyTorch 2.15 CPU, xgboost 3.0.5), so every number below comes from the same setup.
XGBoost moves from 20.7% (Update 1, Kacper's Mac) to 20.5% winner hit; naive baselines are identical.

### Stage 4: Sequence dataset + RNN, LSTM, Temporal CNN
- **Shared sequence dataset** (`src/features/sequences.py`, cached in `data/processed/sequences.npz`):
  58,663 forecast tasks; for each start the context is the horse's previous ≤ 32 starts
  (mean 12.3). Per step: PI, 10 known-future covariates (distance, surface, venue, going,
  class, relative draw, weight carried, log rest days, jockey and trainer win rate) and
  2 past-only covariates (finish %, early position %), standardised on train.
  The same arrays feed RNN/LSTM/TCN and all four foundation models, so they see identical information.
- **Models** (`rnn_model.py`, `lstm_model.py`, `tcn_model.py`, shared `deep_common.py`):
  encoder over the context → last hidden state (64 units) → [hidden, upcoming-race covariates]
  → MLP → PI. TCN = 4 causal dilated conv blocks (dilations 1/2/4/8, receptive field 31 starts).
  MSE loss, Adam, early stopping on validation MAE (best after 2–3 epochs; 9k–95k parameters;
  20 s to 6 min training on CPU). Two variants each: `_history` (PI only) and `_full` (+ covariates).

### Stage 5: Foundation models, zero-shot
- One file per model (`timestral_model.py`, `timesfm3_model.py`, `chronos2_model.py`,
  `tirex2_model.py`, shared `foundation_common.py`), official packages and checkpoints:
  `mistralai/Timestral-209M`, `google/timesfm-3.0-pytorch`, `amazon/chronos-2`, `NX-AI/TiRex-2`.
- Same inputs as the deep models. Setting `_history`: PI history only. Setting `_full`: past-only
  covariates as past series + known-future covariates for the history and the upcoming race,
  passed through each model's native covariate interface. Point forecast = median of the
  predicted distribution. No training, so they are scored on the test season only.
- TiRex‑2 is run with `pad_context=False` (no padding of our ≤ 32-step contexts to its
  2048-step window): on 300 test forecasts this was 4× faster with the same accuracy
  (MAE 0.673 vs 0.681). TiRex‑2 with covariates is still pending (≈ 2 h on our CPU).

### Results, test season 2025/26 (750 races; random pick 8.1%)

| Model | Type | MAE ↓ | Winner hit ↑ | Top‑3 hit ↑ | Spearman ↑ | NDCG@3 ↑ |
|---|---|---|---|---|---|---|
| *market_odds* | reference | – | 29.6% | 59.6% | 0.504 | 0.513 |
| lstm_full | deep (trained) | 0.567 | **23.5%** | 48.8% | **0.401** | 0.418 |
| tcn_full | deep (trained) | 0.571 | 20.9% | **48.9%** | 0.397 | **0.419** |
| rnn_full | deep (trained) | **0.563** | 22.9% | 48.1% | 0.396 | 0.410 |
| xgb_full | classical ML | 0.587 | 20.5% | 48.3% | 0.376 | 0.401 |
| xgb_history | classical ML | 0.587 | 17.2% | 44.7% | 0.347 | 0.376 |
| tcn_history | deep (trained) | 0.575 | 16.9% | 43.2% | 0.321 | 0.370 |
| lstm_history | deep (trained) | 0.576 | 15.7% | 41.3% | 0.320 | 0.364 |
| rnn_history | deep (trained) | 0.576 | 15.2% | 41.2% | 0.319 | 0.362 |
| naive_ewm | naive | 0.607 | 16.5% | 40.9% | 0.318 | 0.354 |
| naive_mean_last3 | naive | 0.635 | 16.1% | 40.7% | 0.295 | 0.338 |
| chronos2_full | foundation, zero-shot | 0.635 | 13.6% | 39.9% | 0.289 | 0.344 |
| naive_mean_all | naive | 0.608 | 17.3% | 41.1% | 0.279 | 0.347 |
| chronos2_history | foundation, zero-shot | 0.657 | 14.1% | 39.7% | 0.278 | 0.343 |
| timestral_full | foundation, zero-shot | 0.643 | 14.9% | 38.7% | 0.274 | 0.338 |
| tirex2_history | foundation, zero-shot | 0.620 | 16.0% | 40.3% | 0.270 | 0.342 |
| timesfm3_history | foundation, zero-shot | 0.679 | 12.7% | 34.7% | 0.264 | 0.323 |
| timestral_history | foundation, zero-shot | 0.660 | 13.1% | 36.0% | 0.262 | 0.326 |
| naive_last_value | naive | 0.730 | 13.2% | 40.3% | 0.260 | 0.336 |
| timesfm3_full | foundation, zero-shot | 0.688 | 12.1% | 35.3% | 0.246 | 0.311 |
| prior_only | naive | 0.745 | 8.1% | 25.6% | 0.002 | 0.226 |

95% bootstrap intervals over races (`results/metrics/bootstrap_ci.csv`, `src/evaluation/bootstrap.py`):
- lstm_full: winner hit 23.5% [20.5, 26.5], Spearman 0.401 [0.382, 0.419]
- xgb_full: winner hit 20.5% [17.7, 23.5], Spearman 0.376 [0.357, 0.395]
- naive_ewm: winner hit 16.5% [13.9, 19.2], Spearman 0.318 [0.297, 0.338]
- chronos2_full: winner hit 13.6% [11.2, 16.0], Spearman 0.289 [0.269, 0.309]
- tirex2_history: winner hit 16.0% [13.5, 18.7], Spearman 0.270 [0.250, 0.291]

### Observations
1. **Trained sequence models are the best forecasters so far.** LSTM with covariates picks the winner
   in 23.5% of races (2.9× chance) and has the best ranking quality (Spearman 0.401). Against XGBoost
   it wins in 98% (winner hit) and 100% (Spearman) of paired bootstrap resamples, so the gain is not noise.
   Reading each past start with its own conditions (distance, draw, running style) helps beyond
   XGBoost's summary features.
2. **Zero-shot foundation models are weaker than the simple baselines here.** All four land between
   "last value" and "EWM" (Spearman 0.25–0.29 vs 0.32 for EWM, 0.40 for LSTM). The best zero-shot
   results are TiRex‑2 on history only (16.0% winner hit, lowest MAE 0.620) and Chronos‑2 with
   covariates (Spearman 0.289). Every zero-shot model is significantly below XGBoost (bootstrap).
3. **Why:** a horse's PI is very noisy from start to start (lag-1 autocorrelation 0.38), so the best
   forecast shrinks strongly towards the horse's average. The trained LSTM does exactly that (spread of
   its forecasts SD 0.36, correlation 0.97 with EWM). The zero-shot models were pretrained on smoother
   series and mostly follow the last observation (correlation 0.82–0.90 with the last value, forecast SD
   0.74–0.81). They also cannot know what the covariates mean for a race without seeing our data.
4. Covariates help Chronos‑2 and Timestral slightly (Spearman +0.01) and hurt TimesFM‑3 slightly (−0.02).
   For the trained models covariates matter much more (+0.08 Spearman for LSTM).
5. **Cost:** inference per forecast on CPU (`results/metrics/foundation_runtime.csv`): chronos2_history 8 ms, chronos2_full 100 ms, timesfm3_history 12 ms, timesfm3_full 146 ms, timestral_history 11 ms, timestral_full 233 ms, tirex2_history 13 ms.
   With covariates every covariate is an extra input series, so cost grows ~10–20×. The deep models
   train in minutes and predict the whole test season in seconds.
6. This sets up the main question of stage 6: **does fine-tuning teach the foundation models this
   shrinkage and the meaning of the covariates?** If yes, they should move from the naive level
   towards (or past) the LSTM.

### Extra analysis: error by history length (`src/evaluation/by_history_length.py`)
| MAE of PI forecast | 1–5 starts (n=2,338) | 6–15 starts (n=3,117) | 16+ starts (n=3,365) |
|---|---|---|---|
| lstm_full | 0.615 | 0.554 | 0.547 |
| xgb_full | 0.638 | 0.576 | 0.563 |
| naive_ewm | 0.719 | 0.575 | 0.560 |
| tirex2_history | 0.775 | 0.577 | 0.554 |
| chronos2_full | 0.783 | 0.608 | 0.558 |
| timestral_full | 0.820 | 0.603 | 0.556 |
| timesfm3_full | 0.976 | 0.611 | 0.559 |

- The gap between zero-shot foundation models and the rest comes almost entirely from **horses with a
  short history**: with 1–5 previous starts their error is 0.78–0.98 vs 0.61 for LSTM, because they
  extrapolate from very few noisy points.
- With **16+ starts they are competitive**: TiRex‑2 (0.554), Timestral (0.556) and Chronos‑2 (0.558) match
  the EWM baseline (0.560) and XGBoost (0.563), and are close to the LSTM (0.547).
- So the pretrained models need longer contexts; fine-tuning on short horse careers is the obvious fix to test.
  (Figure: `results/figures/mae_by_history_length.png`.)

### First fine-tuning experiment: Chronos‑2 with LoRA (start of stage 6)
- `src/models/finetune_chronos2.py`: Chronos‑2's built-in `fit()` with LoRA (rank 8), trained on the
  train-season series of 2,889 horses (PI + all covariates), model selection on 1,324 horses whose last
  start is in the validation season, scored on the test season exactly like the zero-shot run.
  300 steps × batch 256, learning rate 5e-5, context 32: 29 min on CPU; the LoRA adapter is 4.7 MB
  (`results/checkpoints/chronos2_lora_full/finetuned-ckpt`).

| Chronos‑2 with covariates | MAE ↓ | Winner hit ↑ | Spearman ↑ | MAE, 1–5 starts | MAE, 16+ starts |
|---|---|---|---|---|---|
| zero-shot | 0.635 | 13.6% | 0.289 | 0.783 | 0.558 |
| **LoRA fine-tuned** | **0.600** | **16.1%** | **0.303** | **0.717** | **0.546** |
| (for comparison) LSTM full | 0.567 | 23.5% | 0.401 | 0.615 | 0.547 |

- Fine-tuning helps on every metric; in paired bootstrap the fine-tuned model is better than zero-shot in
  98.5% (winner hit) and 98.9% (Spearman) of resamples. It is now the best foundation-model result
  (≈ EWM level) and, for horses with 16+ starts, as accurate as the LSTM (MAE 0.546 vs 0.547).
- It is still clearly behind the trained deep models overall, mainly on short histories. This was a
  short, untuned run (one learning rate, 300 steps, ~1 pass over the horses; validation loss was
  still falling), so longer training, full fine-tuning and the history-only variant come next.

### Next update: stage 6, fine-tuning
- **Chronos‑2:** continue from the first LoRA run above: more steps, learning-rate sweep, full fine-tuning,
  history-only variant (`src/models/finetune_chronos2.py`).
- **TimesFM‑3:** LoRA via the official fine-tuning example.
- **Timestral:** open PyTorch weights; own training loop with quantile (pinball) loss, starting from the
  small 5M / 28M checkpoints (faster on CPU), then 209M if feasible.
- **TiRex‑2:** open release has no fine-tuning (paid PRO feature), so it stays a zero-shot reference;
  its covariate run will be completed.
- Variables to study: LoRA vs full, amount of training data (10 / 25 / 50 / 100%), number of steps.
- Fine-tuning on CPU is slow; we will use a GPU (Google Colab / PC) where needed.

---

## Update 3 (16 Nov 2026): stage 6 fine-tuning, first version of the app

### Stage 6: Fine-tuning the foundation models
All fine-tuning uses the same protocol: train on forecast tasks from the **train seasons only**,
choose the recipe / best step on the **validation season**, score once on the **test season** with the
same inference code as the zero-shot run. Every run is logged in `results/metrics/finetune_sweeps.csv`
(recipe, best validation loss, test metrics, time); `src/experiments/finetune_plan.py` reproduces them all.

| Model | How it is fine-tuned | Script |
|---|---|---|
| Chronos‑2 (120M) | built-in `fit()`: LoRA or full fine-tuning, quantile loss | `finetune_chronos2.py` |
| Timestral (28M, 209M) | no public fine-tuning code → own PyTorch loop on the open weights: pinball loss over its quantiles, random sign flip (matches its symmetric averaging), full fine-tuning — *written and smoke-tested, full runs postponed* | `finetune_timestral.py` |
| TimesFM‑3 (331M) | no fine-tuning code in the package → own loop, **partial** fine-tuning of the last 2 transformer blocks + output head (34M params) — *written and smoke-tested, full runs postponed* | `finetune_timesfm3.py` |
| TiRex‑2 | open release has no fine-tuning (paid PRO feature) → zero-shot reference only | – |

Two practical problems solved on the way:
- TimesFM‑3's `decode()` is wrapped in `@torch.no_grad`; we call the unwrapped function. With
  left-padded (masked) contexts its de-normalisation produced 0/0 in the backward pass, which turned every
  gradient into NaN after one step. Positions that do not affect the loss are zeroed where they enter the
  output head (`_nan_guard`), after which training is stable.
- Chronos‑2 needs the `peft` package for LoRA.

#### Chronos‑2, target history only: learning rate and LoRA vs full fine-tuning (300 steps × 128 series)
| Variant | MAE ↓ | Winner hit ↑ | Spearman ↑ | Best val. loss ↓ | Train time (CPU) |
|---|---|---|---|---|---|
| zero-shot | 0.657 | 14.1% | 0.278 | – | – |
| LoRA, lr 5e‑5 | 0.595 | 17.3% | 0.303 | 1.4303 | 18 min |
| LoRA, lr 2e‑4 | 0.593 | 17.3% | 0.312 | 1.4189 | 16 min |
| **LoRA, lr 1e‑3** (best validation loss → selected) | 0.602 | 16.9% | 0.314 | 1.4144 | 10 min |
| full fine-tune, lr 1e‑5 | 0.596 | 17.2% | 0.320 | 1.4223 | 13 min |

#### Chronos‑2, how much training data is needed (LoRA, lr 1e‑3, 300 steps)
| Training horses | MAE ↓ | Winner hit ↑ | Spearman ↑ | Best val. loss ↓ | Train time (CPU) |
|---|---|---|---|---|---|
| 0 (zero-shot) | 0.657 | 14.1% | 0.278 | – | – |
| 10% (287) | 0.595 | 17.6% | 0.302 | 1.4131 | 10 min |
| 25% (722) | 0.597 | 15.9% | 0.318 | 1.4104 | 10 min |
| 50% (1437) | 0.596 | 16.9% | 0.322 | 1.4188 | 12 min |
| 100% (2,889) | 0.602 | 16.9% | 0.314 | 1.4144 | 10 min |

#### Chronos‑2 with covariates: LoRA vs full fine-tuning (300 steps × 256 series)
| Variant | MAE ↓ | Winner hit ↑ | Spearman ↑ | Best val. loss ↓ | Train time (CPU) |
|---|---|---|---|---|---|
| zero-shot | 0.635 | 13.6% | 0.289 | – | – |
| LoRA, lr 5e‑5 (Update 2) | 0.600 | 16.1% | 0.303 | 0.0984 | 29 min |
| **full fine-tune, lr 1e‑5** | 0.597 | 17.2% | 0.317 | 0.0974 | 29 min |
| (reference) LSTM with covariates | 0.567 | 23.5% | 0.401 | – | – |

#### Timestral and TimesFM‑3
Their fine-tuning code is written and smoke-tested (a few steps on a small sample), but the full runs
were postponed by the team: on our 2-core CPU they take 1–3 h each, and Chronos‑2 (built-in, documented
fine-tuning) was prioritised. They can be run with
`python -m src.experiments.finetune_plan --only timestral timesfm3` (a GPU makes this minutes).

### Ensembles (`src/models/ensemble.py`)
Weighted average of the PI forecasts of two or three models; the weights (grid 0.1) are chosen on the
validation season by Spearman, then the ensemble is scored once on the test season (750 races).
The fine-tuned Chronos‑2 used here is the full fine-tune with covariates, which was also run on the
validation season for this purpose.

| Model | Weights (chosen on validation) | MAE | Winner hit | Spearman | NDCG@3 |
|---|---|---|---|---|---|
| lstm_full | – | 0.567 | 23.5% | 0.401 | 0.418 |
| ens_lstm_chronos2ft | LSTM 0.9, Chronos‑2 FT 0.1 | 0.567 | 23.6% | 0.401 | 0.421 |
| ens_lstm_xgb | LSTM 0.7, XGBoost 0.3 | 0.571 | 21.6% | 0.403 | 0.419 |
| ens_lstm_xgb_chronos2ft | LSTM 0.7, XGBoost 0.3, Chronos‑2 FT 0.0 | 0.571 | 21.6% | 0.403 | 0.419 |
| chronos2_ft_full | – | 0.597 | 17.2% | 0.317 | 0.362 |
| xgb_full | – | 0.587 | 20.5% | 0.376 | 0.401 |

### Observations
1. **Fine-tuning clearly helps Chronos‑2.** Every recipe beats zero-shot: target history only, Spearman
   0.278 → 0.30–0.32 and MAE 0.657 → 0.595–0.602; with covariates 0.289 → 0.317 and MAE 0.635 → 0.597.
   In paired bootstraps the fine-tuned models beat zero-shot in 99.6–100% of resamples.
2. **The recipe matters little.** Learning rates 5e‑5…1e‑3 and LoRA vs full fine-tuning give similar test
   results (differences ≈ ±0.02 Spearman, within noise). With covariates, full fine-tuning was slightly better
   than LoRA (validation loss 0.0974 vs 0.0984, test Spearman 0.317 vs 0.303) at the same training time
   (29 min); LoRA's advantage is size: a 4.7 MB adapter instead of a 478 MB model copy.
3. **Very little data is enough.** 10% of the training horses (287) already gives most of the gain; 25–100%
   do not improve consistently. Fine-tuning mainly teaches something simple: our PI series are short and
   noisy, so the forecast should shrink towards the horse's level instead of following the last start.
4. **Still behind the trained deep models.** Fine-tuned Chronos‑2 reaches the level of the EWM baseline
   (Spearman 0.317 vs 0.318) and is below XGBoost (20.5% winner hit) and clearly below the LSTM (23.5%, 0.401).
   It closes about a quarter of the zero-shot → LSTM gap. The gap is almost entirely on short histories
   (1–5 previous starts: MAE 0.708 vs 0.615 for LSTM); for horses with 16+ starts it equals the LSTM
   (0.547 vs 0.547).
5. **Ensembles bring no significant gain.** For LSTM + fine-tuned Chronos‑2 the validation picks weights
   0.9 / 0.1; on test it equals the LSTM (23.6% vs 23.5%, Spearman 0.401). Their forecasts correlate 0.86 and
   Chronos is less accurate, so it adds little new information. LSTM + XGBoost (0.7 / 0.3): Spearman +0.002
   (not significant) but winner hit −1.9 pp; in the three-model ensemble Chronos gets weight 0.
6. **On the instructor's expectation that a foundation model should be better:** in this task it is not —
   zero-shot it is clearly worse, and fine-tuning narrows but does not close the gap. Likely reasons: very short
   series (median 12 starts), strong noise, and race-specific covariates whose meaning a general model has to
   learn from our data, which a small LSTM trained end-to-end on 40k such sequences does directly.


### Stage 8 (started early): race predictor app, UI and packaging
- **Engine** `src/app/predict_race.py`: best model (LSTM with covariates). Input: race conditions (date,
  venue, distance, surface, going, class) + runners (horse code or name, draw, weight, jockey, trainer).
  Jockey/trainer form and rest days are computed from the database up to the race date; horses without
  starts get the debutant prior. Output: ranking by forecast PI plus **P(win)** and **P(top‑3)** from
  20,000 simulated races (forecast + Gaussian error with the model's validation residual SD 0.76).
  Replay mode re-predicts a historical race next to its real result; its forecasts match the evaluation
  pipeline exactly.
- **No PyTorch in the app** (`src/app/numpy_lstm.py`): the LSTM (~30k weights) is exported to NumPy and
  its forward pass re-implemented; max difference to PyTorch 2.4e‑7 on 2,000 forecasts. The app therefore
  runs on Kacper's Intel Mac (no PyTorch builds) and the packaged app is much smaller.
- **UI** `src/app/ui.py` (Streamlit, opens in the browser): tabs *Predict a new race* (form + editable runner
  table, ranking, win-chance chart), *Replay a past race* (any test-season race vs real result), *Model
  comparison* (leaderboard + figure). Screenshots: `results/figures/app_ui_new_race.png`, `app_ui_replay.png`.
- **Packaging** `packaging/build_app.py` (PyInstaller, `src/app/launcher.py` starts the server and opens the
  browser): one folder with an executable, no Python needed. Built and run successfully on Linux
  (339 MB, 188 MB zipped); the Windows `.exe` is built with the same script on Windows (PyInstaller cannot
  cross-compile).
- **Why this design:** Streamlit = UI in pure Python reusing the project code, interactive tables/charts,
  cross-platform; NumPy model = no heavy/unsupported dependency; PyInstaller = double-click for people
  without Python. A desktop GUI (Tkinter/PyQt) would need more code for worse tables/charts; a web server
  is unnecessary (Streamlit Community Cloud can host it for free later if a link is wanted).
- Missing for live use: results of the 2026/27 season (public data ends 2026‑07‑15) → HKJC scraper.

### What is left (deadline 7 Dec 2026)
| Task | Planned |
|---|---|
| HKJC scraper for 2026/27 results + live test on an upcoming meeting | by 23 Nov |
| Windows `.exe` built on Windows | by 23 Nov |
| Optional: Timestral / TimesFM‑3 fine-tuning runs (scripts ready) | if time / GPU |
| Final comparison: all models, bootstrap CIs, figures | by 26 Nov |
| Report (5–10 pages, English) | by 3 Dec |
| Presentation (~20 min) | by 6 Dec |

---

## Update 4 (3 Dec 2026): final comparison, betting market, live test at Partynice, final app

### Final comparison
- Bootstrap intervals and the error-by-history-length analysis were re-run with every model, including the
  fine-tuned Chronos‑2 and the ensembles (`results/metrics/bootstrap_ci.csv`, `mae_by_history_length.csv`).
- Fine-tuning summary figure: `results/figures/finetune_summary.png` (recipe, amount of data, LoRA vs full).

### Our model vs the betting market (`src/evaluation/market_comparison.py`)
Market probabilities = 1 / final win odds, normalised per race (bookmaker margin 18.5%). LSTM probabilities from
the race simulation used in the app (forecast + validation error SD 0.74).

| Test 2025/26 | Winner hit | Top‑3 hit | Log-loss of winner ↓ | Flat bet on top pick (ROI) |
|---|---|---|---|---|
| LSTM (ours) | 23.5% | 48.8% | 2.296 | −13.7% [−27.2, −0.1] |
| Betting market (favourite) | 29.6% | 59.6% | 2.025 | −17.6% [−27.3, −7.5] |

- Same top pick as the market in 47.6% of races (then it wins 32.8%); when they disagree the favourite wins 26.7%
  and our pick 15.0%.
- Blend p ∝ p_market^a · p_model^b fitted on validation: a = 1.1, b = 0.0. The odds already contain what the model knows.
- "Value" bets (model probability above the market's) lose 24–26%: no rule beats the bookmaker margin.
- Calibration: LSTM probabilities are well calibrated up to ~20%, under-confident above (`market_vs_model.png`).

### Live test: Wrocław-Partynice, 11 November 2026 (`src/partynice/`)
- Data: official race programme (PDF) and the results page with every runner's form, weight and days since the last
  start (`data/partynice/raw/`). Form figures were checked against the pre-race programme (no information from the
  race itself is used).
- Polish results have no comparable times, so the PI model cannot be applied. A second LSTM was trained on Hong Kong
  data with features both countries publish: finishing positions of the last 16 starts (won, top 3, position, did not
  finish), field size, weight relative to the field (kg), days since the last start, number of previous starts.
  Hong Kong test season: 19.2% winner hit, Spearman 0.370 (full LSTM 23.5%, 0.401). Applied unchanged to Partynice;
  in jump races the model reads the horse's jump form when it has at least two jump starts.
- Result (8 races, 64 starters): our pick won 4 races (Kontradmirał, Sigismundus Rex, Jurorka, Isera) and finished in
  the top 3 in 6; random guessing gives 1.1 winners on average. The programme experts' top-rated horses (★) won
  4.0 races in expectation and ranked the whole field better (mean Spearman 0.59 vs 0.36).

### App (final)
- New tabs: *Partynice 11.11* (summary, per-race ranking vs result and experts' stars), *Results* (leaderboard,
  market comparison, every fine-tuning run) and *How it works*.
- The Partynice model also runs in NumPy, so the app still needs no PyTorch; `packaging/build_app.py` bundles the new files.

---

## Update 5 (3 Dec 2026): longer fine-tuning of Chronos-2

The validation loss of the full fine-tuning run with covariates was still falling at its last (300th) step, so we
checked whether Chronos-2 was simply under-trained.

- Same recipe (full fine-tuning, covariates, all 2,889 training horses, batch 256, lr 1e-5 with linear decay), up to
  2,000 steps; validation loss and a checkpoint every 200 steps; early stopping after 3 checks without improvement.
  The run can be resumed from its last checkpoint (`--resume`), which we used to split it into two sessions.
- Validation loss: 0.0987 (200), 0.0983 (400), **0.0965 (600)**, 0.0976, 0.0970, 0.0972 → stopped at step 1,200,
  the step-600 model is kept. Training time 132 min on a 2-core CPU (300-step run: 29 min).

| Test 2025/26 | Winner hit | Top‑3 hit | Spearman | MAE |
|---|---|---|---|---|
| Chronos-2 zero-shot, covariates | 13.6% | 39.9% | 0.289 | 0.635 |
| Chronos-2 full FT, 300 steps | 17.2% | 41.3% | 0.317 | 0.597 |
| **Chronos-2 full FT, long run** | **17.7%** [14.9, 20.4] | **42.3%** | **0.319** [0.299, 0.338] | 0.598 |
| LSTM, covariates | 23.5% | 48.8% | 0.401 | 0.567 |

- Long vs 300 steps (paired bootstrap, 2,000 resamples of races): winner hit +0.5 points [−0.7, +1.9], better in 75%
  of resamples; Spearman +0.002; MAE +0.002. The forecasts of the two models correlate 0.995; MAE by history length
  is unchanged (0.708 / 0.569 / 0.550).
- Still behind the LSTM in every resample (−5.7 points of winners, −0.082 Spearman). An LSTM + long-run ensemble
  again gets weights 0.9 / 0.1 on validation (test 23.3%, Spearman 0.399).
- **Conclusion:** Chronos-2 was not under-trained; the gap to the LSTM is not a matter of training time.
- Code: `src/models/finetune_chronos2.py` (`--eval_every`, `--patience`, `--resume`, `--model_name`),
  `src/experiments/finetune_plan.py --only chronos2_long`, analysis `src/evaluation/finetune_long.py`
  → `results/metrics/finetune_long.json`, `results/figures/finetune_long.png`.
