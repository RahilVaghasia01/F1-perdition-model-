# Apex: F1 Race Outcome Prediction

[![CI](https://github.com/RahilVaghasia01/F1-perdition-model-/actions/workflows/ci.yml/badge.svg)](https://github.com/RahilVaghasia01/F1-perdition-model-/actions/workflows/ci.yml)

A leakage-safe machine learning system that predicts Formula 1 finishing order and podium probabilities, serves them through an API and a dashboard, and measures with confidence intervals whether it actually beats a simple baseline.

**Research question:** can a model built from pre-race information outperform "finish where you start" when predicting finishing positions and podium probabilities?

**Short answer so far:** only marginally. The model produces well-calibrated podium probabilities and a small ranking improvement on development seasons, but none of the improvements over the baseline are statistically distinguishable from zero on the protected hold-out seasons. The project's value is the evaluation rigour and the engineering around it, and this README reports the negative results as plainly as the positive ones.

## What is in the repo

- **Cached ingestion pipeline.** Each F1 session is fetched once and stored as Parquet, with a manifest so re-runs skip everything already downloaded.
- **Leakage-safe features.** Every feature for a race uses strictly earlier races (or, for qualifying and practice, information available before lights-out). Automated tests prove that changing a race's results never changes its own features.
- **Walk-forward evaluation.** Each season is predicted by a model trained only on earlier seasons. Models are compared with a paired bootstrap over races and reported with 95% confidence intervals.
- **Protected hold-out.** Development and tuning use 2019 to 2023. The 2024 to 2026 seasons are scored by a separate script that logs every run to `reports/holdout_log.txt`.
- **FastAPI service and Streamlit dashboard** serving out-of-sample predictions, with a calibration view.

## Results

All numbers are out-of-sample: each season is predicted by models trained on earlier seasons only. Baselines: `grid` ranks drivers by starting position. The served position model is LightGBM trained to predict the change from grid position (`lgbm_resid`).

### Finishing order

| vs the grid baseline (positive = model better) | Spearman | 95% CI | MAE |
|---|---|---|---|
| Development, 2019 to 2023 (104 races), `lgbm` | +0.025 | [+0.006, +0.045] | +0.048, CI includes 0 |
| Development, 2019 to 2023 (104 races), `lgbm_resid` | +0.016 | [-0.002, +0.033] | +0.017, CI includes 0 |
| Hold-out, 2024 to 2026 (70 races), `lgbm_resid` | +0.018 | [-0.002, +0.038] | +0.012, CI includes 0 |

Spearman is the rank correlation between predicted and actual order within a race (higher is better). MAE is the mean absolute error in finishing position (lower is better). The model's ranking gain is small, and the hold-out intervals include zero.

An ablation study (dropping one feature group at a time, development seasons only) found that the full feature set beats a grid-only model by +0.023 Spearman (95% CI [+0.007, +0.040]), but that no single group (driver form, team form, qualifying gaps, circuit history, practice pace) adds anything measurable on its own. They largely carry overlapping information.

### Podium probabilities

Baseline: the historical podium rate for each starting slot.

| Set | Brier (baseline / model) | Log loss (baseline / model) | Brier skill |
|---|---|---|---|
| Development (104 races) | 0.0718 / 0.0718 | 0.2472 / 0.2331 | 0.0% |
| Hold-out (70 races) | 0.0654 / 0.0646 | 0.2211 / 0.2076 | +1.3%, CI [-0.0026, +0.0042] on the Brier difference |

Calibration is close to the diagonal on both sets: when the model says 25% to 45%, podiums happen about that often. Log loss is better than the baseline, while the Brier difference is within noise.

### DNF probability: removed

A DNF classifier scored worse than a constant historical rate on development seasons (Brier 0.1196 vs 0.1125, CI of the difference [-0.0107, -0.0038]) and no better on the hold-out, and it was overconfident. DNFs depend on mechanical failures and incidents that these features cannot see, so it is **not** exposed in the API or dashboard.

### Caveat on the hold-out

Some modelling choices were made after seeing 2024 to 2026 scores in earlier exploratory runs, so the hold-out is protected only from the point the split was introduced. A cleaner test is races that have not happened yet, which is the motivation for a live, self-scored prediction track record (see the roadmap). Races within a season are also not fully independent, so the true confidence intervals are somewhat wider than reported.

## Architecture

```
tif1 (published F1 timing data)
   -> data/raw/{season}/{round}/{session}/*.parquet      cached, tracked by a manifest
   -> data/processed/race_results, quali_results, events, practice_pace
   -> data/processed/features.parquet                    as-of-race features
   -> walk-forward backtest + paired bootstrap           (src/apex/evaluate)
   -> app_data/predictions.parquet                       out-of-sample predictions
   -> FastAPI service  +  Streamlit dashboard
```

**Features** (all available before lights-out):

| Group | Features |
|---|---|
| Starting position | `grid_clean` |
| Driver form | `driver_form` (exponentially weighted recent finishes), `driver_dnf_rate` |
| Team form | `team_form` |
| Qualifying | `quali_gap_pct` (gap to pole), `teammate_quali_gap_pct` |
| Circuit | `circuit_abs_move`, `circuit_dnf_rate`, `driver_circuit_gain` |
| Practice | `practice_pace_pct` (long-run pace gap per compound; about 39% missing, which LightGBM handles natively) |

## API

```powershell
python -m uvicorn apex.serve.api:app --reload
```

Interactive docs at http://127.0.0.1:8000/docs.

| Endpoint | Returns |
|---|---|
| `GET /health` | service status |
| `GET /races?season=2024` | the races that have predictions |
| `GET /predictions/{season}/{round}` | per-driver predicted position, podium probability, grid, and actual finish where known |

## Dashboard

```powershell
python -m streamlit run app/dashboard.py
```

Pick a season and race to see predicted podium probabilities and the predicted order. A second tab shows a calibration plot and the overall podium Brier score.

## Quickstart

Requires Python 3.13.

```powershell
git clone https://github.com/RahilVaghasia01/F1-perdition-model-.git
cd F1-perdition-model-
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev,app]"
```

Run the pipeline end to end:

```powershell
# 1. Download and cache sessions (about 3 minutes per season on first run)
python -m apex.ingest.fetch_sessions --season 2018 --season 2019 --season 2020 --season 2021 --season 2022 --season 2023 --season 2024 --season 2025 --season 2026

# 2. Build tables and features
python -m apex.processing.race_results
python -m apex.processing.quali_results
python -m apex.processing.events
python -m apex.processing.practice_pace
python -m apex.features.build

# 3. Evaluate on development seasons
python -m apex.evaluate.run
python -m apex.evaluate.probability_run
python -m apex.evaluate.ablation

# 4. Build the predictions the API and dashboard serve
python -m apex.serve.predictions
```

The protected hold-out is scored separately and logged, and it should be run sparingly:

```powershell
python -m apex.evaluate.holdout
python -m apex.evaluate.probability_run --holdout
```

Run the tests and linter:

```powershell
python -m pytest
ruff check .
```

A `Dockerfile` for the API service is included. Predictions are baked into the image from `app_data/`.

## Project layout

```
src/apex/
  ingest/        cached session fetching and the manifest
  processing/    race, qualifying, circuit and practice-pace tables
  features/      as-of-race feature pipeline
  evaluate/      metrics, baselines, walk-forward backtests, bootstrap, ablation,
                 probability models and the hold-out runner
  serve/         prediction builder and FastAPI app
app/             Streamlit dashboard
tests/           unit tests, including leakage tests
reports/         hold-out run log
.github/         CI workflow (lint and tests on every push)
```

## Testing

CI runs `ruff` and `pytest` on every push. The tests that matter most for credibility:

- **Predictor isolation:** a spy predictor confirms the backtest never passes it outcome columns or future races.
- **Feature leakage:** altering the results of race N and later must not change the features of races up to N.
- **Walk-forward training:** spy models confirm each test season (for both the position model and the probability models) trains only on earlier seasons.
- **Practice pace and API behaviour:** edge cases for sparse long runs, missing files, unknown races and missing prediction data.

## Limitations

- Only about 24 races a year, so training data is small and the model has limited room to improve on the grid.
- The grid already encodes most of the information in the other features, so extra features show little measurable gain.
- Regulation changes (such as 2022) break historical car performance, and the features are not yet season-aware.
- Pre-race predictions only. There is no in-race model or strategy simulator yet.
- The hold-out is not fully untouched, as described above.

## Roadmap

- [ ] Weather features and a pre-qualifying prediction stage
- [ ] A public, self-scored live prediction track record on upcoming races
- [ ] Scheduled ingestion after each race weekend
- [ ] Lap-time and tyre degradation model, then a strategy simulator
- [ ] Season-aware features across regulation changes

## Data and disclaimer

Timing and results data come from the [tif1](https://pypi.org/project/tif1/) library, which reads published Formula 1 timing data. This is an unofficial project and is not associated with Formula 1, the FIA or any team.