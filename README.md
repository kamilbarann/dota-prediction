# Dota 2 rank prediction

Can a model predict the **rank tier of a Dota 2 match** from post-match statistics? Each match has one of eight labels, from Herald to Immortal. Features combine match totals with statistics aggregated across ten players.

Using the same number of training matches, LightGBM averaged **69.21% accuracy** on random splits and scored **13.40%** when trained on patch 58 and evaluated on patch 59. Removing five time and ID features raised the later-patch result to **23.93%**.

| Features | Shuffled 5-fold CV | Random splits | Patch 58 to 59 |
|---|---:|---:|---:|
| LightGBM, all 61 features | 73.50% | 69.21% | 13.40% |
| LightGBM, time and IDs only | 66.78% | 64.98% | 13.06% |
| LightGBM, without time and IDs | 32.28% | 30.88% | 23.93% |
| LightGBM, 48 gameplay features | 29.63% | 28.14% | 22.52% |
| Logistic regression, 21 gameplay features | 30.29% | 29.01% | 21.57% |

The original Optuna search used labeled matches from both patches. Patch 59 therefore serves as a diagnostic split. An independent test would require another patch or a new tuning run on patch 58 alone.

[Scores and standard deviations](results/metrics.json) · [Reproduction script](main.py) · [Explainability notebook](notebook_m3.py)

## Why the split matters

The 2,872 labeled matches span just four UTC dates. On one of those dates, all 69 matches were Immortal. A model using only start time, day, hour, match ID and sequence number reached **66.78%** in cross-validation. Those fields help identify when the data was collected.

Five-fold cross-validation trains on about 80% of the matches. The other two columns use **1,096 training matches and 1,776 validation matches** each.

The random column averages five stratified splits that mix both patches. Accuracy on patch 59 was **55.81 percentage points** below the random-split mean at the same training size. We kept the parameters from the 30-trial search fixed across LightGBM variants.

## Which features drove the predictions?

The [SHAP analysis](notebook_m3.py) ranks `match_id`, `start_time` and `match_seq_num` highest for LightGBM. The five time and ID features account for **50.26%** of the total mean absolute SHAP importance. For logistic regression, the top features are the gold-per-minute benchmark and last hits per minute.

![Mean absolute SHAP values from the third notebook. Gameplay features dominate logistic regression. Match ID and start time lead for LightGBM.](results/shap-global.png)

*Original figure from the [third notebook export](notebook_m3.html). The horizontal scales differ. Read the ranking within each model.*

A separate experiment used a fixed LightGBM model and a stratified validation set of 575 matches. Each group of columns was shuffled together 20 times.

| Columns shuffled | Mean accuracy | Drop in percentage points |
| --- | ---: | ---: |
| None | 71.48% | — |
| 48 gameplay features | 60.05% | 11.43 |
| 5 time and ID features | 16.71% | 54.77 |

Shuffling measures how much the fitted model relies on a group. The first table shows what happens when the model can learn from the remaining features during retraining.

## Reproduce the results

Use Python 3.14 and `uv` from the repository root. These commands redraw the accuracy comparison from the saved metrics without competition data.

```bash
uv sync --locked
uv run --locked python main.py --plot-only
```

With `competition_train.json` in the project root, run `uv run --locked python main.py` to execute the third notebook, refit the feature variants and regenerate the [metrics](results/metrics.json) and accuracy chart. This reuses the saved LightGBM parameters and leaves [submission.csv](submission.csv) untouched.

## Project notebooks

The notebooks use OpenDota match data from a Kaggle competition in the *Statistics in AI & Data Analysis* course at AGH. All scores above come from the labeled training set. The 800 competition test matches are unlabeled. Both JSON files are excluded from Git.

| Notebook | Analysis |
| --- | --- |
| [1. Baseline](notebook.py) | Match-level features, exploration and logistic regression |
| [2. Model selection](notebook_m2.py) | Feature comparisons, Optuna tuning and 800 submission predictions |
| [3. Explainability](notebook_m3.py) | Reconstructed models, global and local SHAP, permutation importance, PDP and ICE |

Open a notebook with `uv run --locked marimo edit notebook_m3.py` or download the [HTML report](notebook_m3.html) to view it locally. The first two notebooks also require `competition_test.json`. **Both overwrite `submission.csv` when run.**
