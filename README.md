# Dota 2 rank prediction

Can a model predict the **rank tier of a Dota 2 match** from post-match statistics? Each match has one of eight labels, from Herald to Immortal. Features combine match totals with statistics aggregated across ten players.

LightGBM reached **73.50% accuracy** in shuffled five-fold cross-validation. When trained on the earlier patch and evaluated on the later one, the same configuration scored **13.40%**. Removing five time and ID features raised accuracy on the later patch to **23.93%**.

![Accuracy for five feature sets. The full LightGBM model leads on random splits, while the model without time and IDs leads on the later patch.](results/accuracy.png)

[Scores and standard deviations](results/metrics.json) · [Reproduction script](main.py) · [Explainability notebook](notebook_m3.py)

## Why the split matters

The 2,872 labeled matches span just four UTC dates. On one of those dates, all 69 matches were Immortal. A model using only start time, day, hour, match ID and sequence number reached **66.78%** in cross-validation. Those fields help identify when the data was collected.

Five-fold cross-validation trains on about 80% of the matches. To check whether a smaller training set explains the drop, we compared two ways of splitting the data. Both used **1,096 training matches and 1,776 validation matches**.

- **Random splits** mixed both patches. The full model averaged **69.21%** over five stratified splits.
- **Chronological split** kept patch 58 for training and patch 59 for validation. The full model scored **13.40%**, below the logistic regression baseline (**21.57%**).

The **55.81 percentage point gap** remains at the same training size. This comparison covers a single patch transition. The original 30-trial Optuna search used all labeled matches, so patch 59 influenced the settings we held fixed across LightGBM variants. The scores are useful for diagnosing reliance on metadata. Performance on a new patch remains an open question.

## Which features drove the predictions?

The [SHAP analysis](notebook_m3.py) ranks `match_id`, `start_time` and `match_seq_num` highest for LightGBM. The five time and ID features account for **50.26%** of the total mean absolute SHAP importance. For logistic regression, the top features are the gold-per-minute benchmark and last hits per minute.

A separate experiment used a fixed LightGBM model and a stratified validation set of 575 matches. Each group of columns was shuffled together 20 times.

| Columns shuffled | Mean accuracy | Drop in percentage points |
| --- | ---: | ---: |
| None | 71.48% | — |
| 48 gameplay features | 60.05% | 11.43 |
| 5 time and ID features | 16.71% | 54.77 |

Shuffling measures how much the fitted model relies on a group. Retraining without that group, as in the chart, lets the model learn from the remaining features.

## Reproduce the results

Use Python 3.14 and `uv` from the repository root. These commands redraw the chart from the saved metrics without competition data.

```bash
uv sync --locked
uv run --locked python main.py --plot-only
```

With `competition_train.json` in the project root, run `uv run --locked python main.py` to execute the third notebook, refit the feature variants and regenerate both files in [results/](results/). This reuses the saved LightGBM parameters and leaves [submission.csv](submission.csv) untouched.

## Project notebooks

The notebooks use OpenDota match data from a Kaggle competition in the *Statistics in AI & Data Analysis* course at AGH. All scores above come from the labeled training set. The 800 competition test matches are unlabeled. Both JSON files are excluded from Git.

| Notebook | Analysis |
| --- | --- |
| [1. Baseline](notebook.py) | Match-level features, exploration and logistic regression |
| [2. Model selection](notebook_m2.py) | Feature comparisons, Optuna tuning and 800 submission predictions |
| [3. Explainability](notebook_m3.py) | Reconstructed models, global and local SHAP, permutation importance, PDP and ICE |

Open a notebook with `uv run --locked marimo edit notebook_m3.py` or download the [HTML report](notebook_m3.html) to view it locally. The first two notebooks also require `competition_test.json`. **Both overwrite `submission.csv` when run.**
