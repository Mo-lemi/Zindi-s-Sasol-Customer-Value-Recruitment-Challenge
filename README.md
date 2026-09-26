# Sasol Customer Value Recruitment Challenge

Solution for the [Zindi Sasol Customer Value Recruitment Challenge](https://zindi.africa/competitions/sasol-customer-value-recruitment-challenge).
For each eligible loyalty customer at the 2025-12-01 cutoff, it predicts three things for the following three months (Dec 2025 to Feb 2026):

- `CLV_fuel`: fuel litres, submitted as `ln(1+y)/s`
- `CLV_nonfuel`: non-fuel spend in rands (excluding tax), submitted as `ln(1+y)/s`
- `Opportunity`: one of 17 behaviour labels (Inactivity, Stable, existing-category growth or new-category adoption)

## Setup

Requires Python 3.13.

```bash
pip install -r requirements.txt
```

The competition data isn't in this repo because the rules don't allow it to be redistributed.
Download these files from the competition's Data page into `Data/`:

```
Data/train.csv
Data/test.csv
Data/SampleSubmission.csv
Data/label_rules.py
Data/label_config.json
```

## Run

```bash
python train.py              # validate, then write submissions/submission.csv
python train.py --no-submit  # validation only
```

The first run builds the feature snapshots in about 1.5 minutes and caches them in `cache/`.
Delete `cache/` after changing `features.py`.
All models use a fixed seed (`SEED = 42`), so re-runs give identical output.

## Approach

**Training data from rolling snapshots.** `train.csv` holds only raw transactions, so the pipeline builds its own labelled examples.
For every month start from 2024-06-01 to 2025-09-01 (16 cutoffs), the organisers' `label_rules.raw_labels` gives the exact targets for the three months after the cutoff.
`features.build_features` computes customer features using only transactions before that cutoff.
The result is about 68k training rows with no leakage from the future, built the same way as the test cutoff.

**Features** (`features.py`, about 160 per customer):
- activity: basket counts, recency, tenure, gaps between visits, recency relative to the usual gap
- fuel litres and non-fuel spend over the exact previous calendar quarter, over 30/60/180/365-day windows and all-time, plus six monthly lags and trend terms
- fuel basket size and recency, and non-fuel basket recency
- store count and top-store share, returns, and category breadth
- for each category in scope: qualifying basket count, previous-quarter spend, all-time spend and days since the last purchase. These drive the growth and adoption labels.
- quarter-over-quarter context: fuel rands and non-fuel spend in the quarter before last, and the previous quarter compared with the customer's 12-month average (growth labels compare quarter to quarter)
- regularity: weeks active out of the last 13, variability of weekly litres, median gap between fuel purchases
- same season last year: activity in the outcome window shifted back 12 months, and in the quarter before it. These are left missing when the release doesn't cover the window, which is the case for cutoffs before 2025-04-01 and 2025-07-01 respectively.
- the growth rule as features: for each category, the customer's average quarterly spend over the last 12 months minus last quarter's spend, which estimates the increase if spending returns to normal. Each category is flagged if that increase would pass the R20 and 25% thresholds. These are summarised by label group (Fuel, Beverages, Food & beverage, Other) as the largest increase, the number of qualifying categories and the group that would win. Each category also gets spend for the quarter before last and for the last 12 months.
- the cutoff month, for seasonality

**Models.** LightGBM throughout.
Each regression target uses a two-part model, because about 30% of customers have a target of exactly zero: a binary classifier for P(any spend) multiplied by a regressor trained only on customers who spent, clipped at 0.
`Opportunity` uses two 17-class classifiers, one of them more strongly regularised, whose probabilities are averaged (`CLF_CONFIGS`).
The class chosen is the argmax of the log-probabilities plus a bias for each class (`CLASS_BIAS` in `train.py`).
Weighted F1 rewards predicting the smaller growth and adoption classes more often than plain argmax does.

**Validation.** There are two time-based folds, with validation cutoffs 2025-08-01 and 2025-09-01.
Each fold trains only on snapshots whose outcome window ends by the validation cutoff.
The final model is refit on all 16 snapshots using the average best iteration from the folds plus 10%.

## Scoring

The leaderboard normalises each RMSE by the starter notebook's RMSE (`x_max`) before weighting:

```
score = 0.3·(1 − RMSE_fuel/0.740) + 0.3·(1 − RMSE_nonfuel/0.816) + 0.4·weighted_F1
```

The `x_max` values were inferred from leaderboard sub-scores (Zindi discussion 34991) and reproduce the public score to 9 decimal places.
`train.py` reports this score for each validation fold.
A 0.01 change in either RMSE is worth about as much as a 0.01 change in F1.

## Results

| | Score | RMSE fuel | RMSE non-fuel | Weighted F1 |
|---|---|---|---|---|
| Baseline: repeat last quarter, predict "Stable" (2025-09-01 cutoff) | 0.024 | 0.691 | 0.930 | 0.113 |
| v1 validation, 2025-09-01 cutoff | 0.2841 | 0.602 | 0.749 | 0.509 |
| v1 public leaderboard | 0.29996 | 0.593 | 0.727 | 0.519 |
| v2 validation, 2025-09-01 cutoff | 0.2858 | 0.596 | 0.746 | 0.505 |
| v2 public leaderboard | 0.29969 | 0.590 | 0.727 | 0.516 |
| v3 public leaderboard | 0.30476 | 0.590 | 0.727 | 0.528 |
| v4 public leaderboard | 0.30840 | 0.589 | 0.727 | 0.537 |
| v5 public leaderboard | 0.30918 | 0.5887 | 0.7258 | 0.537 |

- **v2** added the quarter-over-quarter, regularity and same-season features, and a more strongly regularised regressor (`num_leaves=31`, `min_child_samples=500`, `colsample_bytree=0.3`, `learning_rate=0.02`). Fuel RMSE went down; the F1 change was within noise.
- **v3** changed only how the `Opportunity` label is chosen: it added the class biases. The biases were tuned on three of the four 2025-06..09 folds and scored on the fourth, rotating through all four. Weighted F1 rose on every fold, from 0.498 to 0.508 on average. On the public leaderboard, F1 rose from 0.516 to 0.528.

- **v4** added the growth-rule features, averaged the two classifiers and re-tuned the biases. Scored the same held-out way as v3, F1 rose from 0.508 to 0.513, with regression unchanged. On the public leaderboard, F1 rose from 0.528 to 0.537.

- **v5** replaced each single regressor with the two-part model. Over 4 folds, RMSE went from 0.5978 to 0.5970 for fuel (better on every fold) and from 0.7398 to 0.7390 for non-fuel. The `Opportunity` labels are identical to v4.

The validation scores `train.py` prints from v3 onwards are optimistic, because the biases were tuned on those same folds.

These gave no reliable improvement:
- recency-weighting snapshots, dropping early snapshots, adding mid-month cutoffs
- matching the predicted class mix to the latest labelled quarter
- extra weight on rare classes during training (F1 0.506, because it overlaps with the biases)
- averaging 3 seeds per classifier (F1 0.5121 vs 0.5127)
- adding an extra-trees GBDT or a LightGBM random forest to the ensemble (F1 0.511 at best)
- lapse-history features, such as the longest past gap and past return rate. They predict inactivity well on their own, but made F1 worse on all four folds (0.507), probably because recency and gap features already carry the signal.
- 3-seed averaging for the regressors

## Files

| File | Purpose |
|---|---|
| `features.py` | Customer-level feature engineering at a cutoff |
| `train.py` | Snapshot generation, validation, final fit and submission |
| `requirements.txt` | Pinned dependencies |
