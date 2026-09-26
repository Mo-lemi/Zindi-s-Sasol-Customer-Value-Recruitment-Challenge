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
- the cutoff month, for seasonality

**Models.** Three LightGBM models: regressions on the normalised `CLV_fuel` and `CLV_nonfuel` targets (predictions clipped at 0), and a 17-class classifier for `Opportunity`.

**Validation.** There are two time-based folds, with validation cutoffs 2025-08-01 and 2025-09-01.
Each fold trains only on snapshots whose outcome window ends by the validation cutoff.
The final model is refit on all 16 snapshots using the average best iteration from the folds plus 10%.

## Results

| | RMSE fuel | RMSE non-fuel | Weighted F1 |
|---|---|---|---|
| Baseline: repeat last quarter, predict "Stable" | 0.691 | 0.930 | 0.113 |
| Validation, 2025-09-01 cutoff | 0.602 | 0.749 | 0.509 |
| Public leaderboard (v1) | 0.593 | 0.727 | 0.519 |

Public leaderboard score for v1: 0.29996.

## Files

| File | Purpose |
|---|---|
| `features.py` | Customer-level feature engineering at a cutoff |
| `train.py` | Snapshot generation, validation, final fit and submission |
| `requirements.txt` | Pinned dependencies |
