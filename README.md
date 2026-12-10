# Apex: F1 Race Outcome Prediction

[![CI](https://github.com/RahilVaghasia01/F1-perdition-model-/actions/workflows/ci.yml/badge.svg)](https://github.com/RahilVaghasia01/F1-perdition-model-/actions/workflows/ci.yml)

A leakage-safe machine learning pipeline that predicts Formula 1 finishing order and measures, with uncertainty, whether it actually beats a simple baseline.

**Research question:** can a model built from pre-race information outperform "finish where you start" when predicting finishing positions?

> **Status: early.** The data pipeline, evaluation harness and first models are built and tested. The model currently shows a small ranking improvement over the grid baseline and no demonstrated improvement in position error. See [Results](#results) for the numbers and their uncertainty.

## Why this project

Most F1 prediction projects report a single accuracy number on a random split, which leaks the future into training. Apex is built around the opposite idea: the evaluation is the product.

- **Walk-forward backtesting.** For each season N, the model trains only on seasons before N.
- **As-of features.** Every feature for a race is computed from strictly earlier races (`shift(1)` before any rolling average), and a test proves that changing a race's results never changes its own features.
- **Honest comparison.** Models are compared with a paired bootstrap over 174 races, reporting a 95% confidence interval rather than a bare average.

## Results

Walk-forward backtest over the 2019 to 2026 seasons (174 races). Each season is predicted by a model trained on earlier seasons only.

| Predictor | What it does |
|---|---|
| `grid` | Finish where you start (pit-lane starts go last) |
| `constructor_form` | Rank by the team's mean finish over its last 5 races |
| `lgbm` | LightGBM predicting finishing position directly |
| `lgbm_resid` | LightGBM predicting the change from grid position |

Metrics: **MAE** is the mean absolute error in finishing position (lower is better). **Spearman** is the rank correlation between predicted and actual order within a race (higher is better).

| Baseline | MAE | Spearman |
|---|---|---|
| `grid` | 3.452 | 0.631 |
| `constructor_form` | 3.835 | 0.594 |

Improvement of `lgbm_resid` over the `grid` baseline (positive means the model is better), with a 95% paired-bootstrap interval:

| Metric | Mean improvement | 95% CI | Better in |
|---|---|---|---|
| Spearman | +0.017 | [+0.004, +0.031] | 53% of races |
| MAE | +0.016 | [-0.069, +0.102] | 47% of races |

**Reading this honestly:** the ranking gain is small and its interval only just excludes zero. The position-error interval includes zero, so there is no demonstrated improvement in MAE. Races within a season are not fully independent, so the true intervals are somewhat wider than shown. Qualifying-gap and circuit-history features did not move these numbers measurably beyond the grid position they already encode.

## How it works

```
tif1 (published F1 timing data)
   -> data/raw/{season}/{round}/{session}/*.parquet     (cached, manifest-tracked)
   -> data/processed/race_results.parquet               (one row per driver per race)
   -> data/processed/quali_results.parquet
   -> data/processed/events.parquet                     (circuit lookup)
   -> data/processed/features.parquet                   (as-of-race features)
   -> walk-forward backtest + paired bootstrap
```

**Cached ingestion.** Each session is fetched once. A manifest records what has been ingested, so re-running the fetcher skips everything already done and finishes in seconds.

**Features** (all computed from earlier races only):

| Group | Features |
|---|---|
| Starting position | `grid_clean` |
| Driver form | `driver_form` (exponentially weighted recent finishes), `driver_dnf_rate` |
| Team form | `team_form` |
| Qualifying | `quali_gap_pct` (gap to pole), `teammate_quali_gap_pct` |
| Circuit | `circuit_abs_move`, `circuit_dnf_rate`, `driver_circuit_gain` |

## Quickstart

Requires Python 3.13.

```powershell
git clone https://github.com/RahilVaghasia01/F1-perdition-model-.git
cd F1-perdition-model-
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the pipeline end to end:

```powershell
# 1. Download and cache sessions (about 3 minutes per season on first run)
python -m apex.ingest.fetch_sessions --season 2018 --season 2019 --season 2020 --season 2021 --season 2022 --season 2023 --season 2024 --season 2025 --season 2026

# 2. Build tables and features
python -m apex.processing.race_results
python -m apex.processing.quali_results
python -m apex.processing.events
python -m apex.features.build

# 3. Backtest and compare
python -m apex.evaluate.run
```

Run the tests and linter:

```powershell
python -m pytest
ruff check .
```

## Project layout

```
src/apex/
  ingest/        cached session fetching and the manifest
  processing/    race results, qualifying results and circuit lookup tables
  features/      as-of-race feature pipeline
  evaluate/      metrics, baselines, walk-forward model backtest, bootstrap comparison
tests/           unit tests, including leakage tests
.github/         CI workflow (lint and tests on every push)
Dockerfile       container for the ingestion job
```

## Testing

CI runs `ruff` and `pytest` on every push. The tests that matter most for credibility:

- **Predictor isolation.** A spy predictor confirms that the backtest never passes it outcome columns or future races.
- **Feature leakage.** Altering the results of race N and later must not change the features of races up to N.
- **Walk-forward training.** A spy model confirms each test season trains only on earlier seasons.

## Limitations

- Only about 24 races a year, so training data is small and the model has limited room to improve on the grid.
- Regulation changes (such as 2022) break historical car performance, and the features are not yet season-aware.
- No practice-session pace, tyre or weather information yet.
- Predictions are pre-race only. There is no in-race model or strategy simulator yet.

## Roadmap

- [ ] Ablation study: drop one feature group at a time to see which ones help
- [ ] Practice long-run pace and weather features
- [ ] Probability outputs for podium and DNF, with calibration checks
- [ ] Prediction API and an interactive dashboard
- [ ] Scheduled ingestion and a public, self-scored prediction track record
- [ ] Lap-time and tyre degradation model, then a strategy simulator

## Data and disclaimer

Timing and results data come from the [tif1](https://pypi.org/project/tif1/) library, which reads published Formula 1 timing data. This is an unofficial project and is not associated with Formula 1, the FIA or any team.