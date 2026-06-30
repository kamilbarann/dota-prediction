# Dota 2 Rank Prediction

Predicting the **rank tier** a Dota 2 match was played at, from its match
statistics. Dota 2 has eight ranks (Herald, Guardian, Crusader, Archon, Legend,
Ancient, Divine, Immortal); given per-match and per-player statistics from the
[OpenDota](https://www.opendota.com) platform, the task is to classify the
match's tier. Built as the multi-milestone project for the *Statistics in AI &
Data Analysis* course at AGH, and submitted to an in-class Kaggle competition.

## Approach

The project is split into three milestones, each in its own
[marimo](https://marimo.io) notebook:

- **`notebook.py` — Milestone 1: exploration & first model**
  Flattening the nested match JSON into one row per match, feature engineering
  (aggregations over the 10 players, match-level features), exploratory analysis,
  and a baseline **logistic-regression** classifier on gameplay features.

- **`notebook_m2.py` — Milestone 2: gradient boosting**
  Extended feature engineering, cross-validation, and a **LightGBM** model tuned
  with **Optuna** (30 trials). This is the main competition model.

- **`notebook_m3.py` — Milestone 3: explainability**
  **SHAP** (global feature-importance rankings and local per-match explanations)
  and **LIME** applied to the M1 and M2 models, comparing which model's reasoning
  is more meaningful for the prediction target. Rendered report:
  [`notebook_m3.html`](notebook_m3.html).

`submission.csv` is the Kaggle submission produced by the M2 model. The milestone
briefs are in `proj_milestone_1.md`–`proj_milestone_3.md`.

## Stack

- **Python ≥ 3.14**, managed with [`uv`](https://docs.astral.sh/uv/)
- **marimo** — reactive notebooks
- **pandas**, **NumPy**, **scikit-learn** — data wrangling & baseline model
- **LightGBM** + **Optuna** — main model and hyperparameter tuning
- **SHAP**, **LIME** — model explainability

## Data

The competition datasets are **not committed** (the training file alone is ~78 MB):

- `competition_train.json` — ~2,900 matches with a `tier` label
- `competition_test.json` — 800 matches without labels

Place both JSON files in the project root before running the notebooks. They come
from the course's Kaggle competition page (raw match data exported from OpenDota).

## Setup

```bash
uv sync
```

## Running

```bash
uv run marimo edit notebook.py       # Milestone 1
uv run marimo edit notebook_m2.py    # Milestone 2
uv run marimo edit notebook_m3.py    # Milestone 3
```
