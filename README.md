# Sasol Customer Value Recruitment Challenge

Solution for the [Zindi Sasol Customer Value Recruitment Challenge](https://zindi.africa/competitions/sasol-customer-value-recruitment-challenge).

## Overview

For every loyalty customer with at least three purchases before 2025-12-01, the solution predicts three things about the next three months (December 2025 to February 2026):

| Target | Meaning | Submitted as |
|---|---|---|
| `CLV_fuel` | Fuel volume in litres | `ln(1+y)/s`, with `s` = 2.3528 |
| `CLV_nonfuel` | Non-fuel spend in rands, excluding tax | `ln(1+y)/s`, with `s` = 2.4201 |
| `Opportunity` | One of 17 behaviour labels: Inactivity, Stable, growth in an existing category, or adoption of a new one | Label |

Two things make the problem tricky:
- **No labelled training set is provided.** `train.csv` is raw transactions, so the pipeline has to build its own labelled examples.
- **`Opportunity` depends on precise rules.** The label follows exact definitions in the organisers' `label_rules.py` (thresholds, excluded categories, tie-breaks), so the solution reuses that code instead of re-implementing it.

Best public leaderboard score: **0.30918** (v5); v6 is pending. See [Results](#results).

## Quick start

Tested with Python 3.13.14 on Windows 11 (Intel Core i5-1035G1, 4 cores / 8 threads, 20 GB RAM, no GPU).

```bash
pip install -r requirements.txt
```

The competition data isn't in this repository, because the rules don't allow it to be redistributed.
Download these files from the competition's Data page into `Data/`:

```
Data/train.csv            Data/label_rules.py
Data/test.csv             Data/label_config.json
Data/SampleSubmission.csv
```

Then run:

```bash
python train.py              # validation report, then submissions/submission.csv
python train.py --no-submit  # validation report only
python compare_decisions.py  # compare Opportunity decision rules on four folds (optional)
```

| Script | What it does | Run time (clean run) |
|---|---|---|
| `train.py` | Builds the 16 training snapshots and the test snapshot, reports two validation folds, refits on everything and writes the submission | ~14 min: snapshots 2, validation folds 8.5, final fit 3 |
| `compare_decisions.py` | Trains the classifiers on four validation folds and compares argmax, tuned class biases and the expected-F1 rule | ~15 min |

Runs are fully reproducible. Every model uses `random_state=42`, and a clean rebuild reproduces the submitted file exactly.

## Pipeline

```mermaid
flowchart LR
    A[train.csv<br/>467,880 line items] --> B[label_rules.load_transactions<br/>exact decimal parsing]
    B --> C[features.add_columns<br/>fuel / in-scope / qualifying flags]
    C --> D{For each cutoff}
    D -->|16 monthly cutoffs<br/>2024-06-01 .. 2025-09-01| E[label_rules.raw_labels<br/>targets for the next 3 months]
    D -->|every cutoff incl. 2025-12-01| F[features.build_features<br/>298 features from data<br/>before the cutoff only]
    E --> G[(cache/snap_*.pkl)]
    F --> G
    G --> H[Two-part regressors<br/>CLV_fuel, CLV_nonfuel]
    G --> I[Two averaged classifiers<br/>+ expected-F1 labels<br/>Opportunity]
    H --> J[submissions/submission.csv]
    I --> J
```

**Outputs:**
- `cache/snap_<cutoff>.pkl`: one feature table per cutoff, with targets for the labelled ones. It's rebuilt automatically when missing. Delete `cache/` after changing `features.py`.
- `submissions/submission.csv`: the submission, one row per ID in `test.csv`, in the same order.

## Data processing

- **Loading.** `label_rules.load_transactions` reads every column as a string and parses `Quantity` and `TotalExclAmount` exactly, as integers scaled by 10⁶. That keeps the features' amounts consistent with the organisers' targets. Nothing is edited by hand; all processing is in code.
- **Flags** (`features.add_columns`):
  - `is_fuel`: Level-2 category `Fuel` and line type `Sale_Fuel`, as in the fuel target.
  - `in_scope`: an included category and not an adjustment item.
  - `nonfuel`: in scope and not fuel.
  - `qualifying`: positive quantity and amount.
- **Snapshots.**
  - **Training cutoffs:** 16, one on the first of every month from 2024-06-01 to 2025-09-01.
  - **Targets:** for each cutoff, `label_rules.raw_labels` computes the targets for the following three months, and `label_rules.transform` normalises them.
  - **Features:** `features.build_features` uses only transactions strictly before the cutoff, so there's no leakage from the future.
  - **Test snapshot:** the 2025-12-01 cutoff is built the same way, but without targets.
  - **Size:** 68,467 training rows and 5,488 test rows.
- **Eligibility.** Customers are selected with the organisers' `eligible_ids`: at least three baskets before the cutoff. At 2025-12-01 this gives exactly the 5,488 IDs in `test.csv`, which `train.py` asserts.

## Features

There are 298 features per customer and cutoff, in `features.py`. The Opportunity classifier uses 257 of them; the 41 `x_` features go to the regressors only, because they improved both RMSEs but not the classifier.

| Group | Examples | Why |
|---|---|---|
| Activity | basket counts over 30/90/180 days, recency, tenure, mean and spread of gaps between visits, recency ÷ usual gap | Inactivity is mostly about whether the customer comes back |
| Fuel and non-fuel volume | litres and spend in the exact previous calendar quarter, over 30/60/180/365 days and all-time, six monthly lags, trends | The regression targets are the next quarter's totals |
| Quarter over quarter | fuel rands and non-fuel spend in the quarter before last; the previous quarter against the customer's 12-month average | Growth labels compare the next quarter with the previous one |
| Regularity | weeks active out of the last 13, variability of weekly litres, median gap between fill-ups | Regular commuters are predictable; occasional buyers aren't |
| Same season last year | activity in the outcome window shifted back 12 months, and in the quarter before it (missing where the data doesn't reach) | Seasonality for the December–February test window |
| Per category (all 24 in scope) | qualifying baskets, previous-quarter spend, spend for the quarter before last, 12-month and all-time spend, days since last purchase | Growth and adoption are decided category by category |
| Growth rule | for each category, average quarterly spend minus last quarter's spend, and whether that would pass the R20 and 25% thresholds; summarised by label group (Fuel, Beverages, Food & beverage, Other) | Encodes the label's "largest qualifying increase wins" logic, which trees find hard to learn from raw columns |
| Store and breadth | number of stores, share of visits at the main store, returns, categories bought | Engagement with the convenience store |
| Main store health (`x_`) | days since the main store last traded, its 3-month trend, the share of its customers from 3–6 months ago who have since lapsed | 14 stores closed during the data; customers of a fading store stop coming |
| Habits (`x_`) | mean hour of visit, weekend, weekday-morning-peak and night shares, distinct days active | Commuters and leisure drivers behave differently, especially over the holidays |
| Products (`x_`) | diesel share, premium-grade share, share of lines with a promotion, non-fuel products per basket, number of distinct products, last basket total | Promotion response and basket breadth predict non-fuel spend |
| Fill-ups and lapses (`x_`) | litres in the last 7 and 14 days, last fill-up size, fill-ups last quarter against the customer's usual rate, 6-month litres trend, past gaps over 60 days, longest gap, recency ÷ longest gap | Whether a quiet customer is in a normal gap or has lapsed drives most of the fuel error |

## Models

All models are LightGBM with `random_state=42`. Hyperparameters are in `train.py` (`REG_PARAMS`, `CLF_CONFIGS`).

- **Regression (`CLV_fuel`, `CLV_nonfuel`): a two-part model.** About 30% of customers buy nothing in the outcome window, so their target is exactly zero. A binary classifier estimates P(any spend), and a regressor trained only on customers who did spend estimates the normalised amount. The prediction is the product of the two, which is the expected value that minimises RMSE.
- **Classification (`Opportunity`).** Two 17-class classifiers are averaged: the base settings, and a more regularised version with a lower learning rate (0.02 instead of 0.03), a larger minimum leaf size (300 samples instead of 30) and more feature subsampling (30% of features per tree instead of 70%).
- **Choosing the label** (`train.decide`). Weighted F1 rewards predicting the smaller classes more often than plain argmax does. The labels are chosen together to maximise the expected weighted F1 of the whole set, `Σ_k n_k · 2·TP_k / (n_k + m_k) / N`, with the expected class counts `n_k` and true positives `TP_k` taken from the predicted probabilities and `m_k` the predicted counts. Starting from argmax, each customer in turn moves to the label that most raises this estimate, until nothing changes. The rule has no tuned constants and adapts to the class mix of the set being labelled, which matters because the Inactivity share keeps rising. Up to v5 the label was `argmax(log p + bias)` with biases tuned on validation folds; `compare_decisions.py` compares the two. The competition scores submitted labels with F1, not probabilities, so this is the decision rule for that metric. It isn't the probability thresholding that Zindi rule 4.10 forbids.
- **Iterations.** Validation uses early stopping. The final refit on all 16 snapshots uses the mean best iteration from the validation folds plus 10%.

## Validation and scoring

**Leaderboard score.** Zindi normalises each RMSE by the starter notebook's RMSE (`x_max`) before weighting:

```
score = 0.3·(1 − RMSE_fuel/0.740) + 0.3·(1 − RMSE_nonfuel/0.816) + 0.4·weighted_F1
```

The `x_max` values were inferred from leaderboard sub-scores (Zindi discussion 34991) and reproduce the public score to 9 decimal places. A 0.01 change in either RMSE is worth about as much as a 0.01 change in F1.

**Time-based folds.** A validation fold at cutoff *c* trains only on snapshots whose outcome window ends by *c*, just as the real test cutoff can only learn from the past. Two setups use this:
- **`train.py`** reports folds 2025-08-01 and 2025-09-01. Nothing is tuned on them apart from early stopping.
- **All experiment decisions** used four folds (2025-06-01 to 2025-09-01). Anything tuned on validation predictions, such as the class biases up to v5, was tuned on three folds and scored on the fourth. Local gains measured this way have matched public-leaderboard gains closely.

## Results

| Version | Public score | RMSE fuel | RMSE non-fuel | Weighted F1 | Change |
|---|---|---|---|---|---|
| Baseline | 0.024 | 0.691 | 0.930 | 0.113 | Repeat last quarter, predict "Stable" (validation, 2025-09-01) |
| v1 | 0.29996 | 0.593 | 0.727 | 0.519 | Snapshot pipeline, LightGBM |
| v2 | 0.29969 | 0.590 | 0.727 | 0.516 | Quarter-over-quarter, regularity and same-season features; regularised regressor |
| v3 | 0.30476 | 0.590 | 0.727 | 0.528 | Class biases for the `Opportunity` decision |
| v4 | 0.30840 | 0.589 | 0.727 | 0.537 | Growth-rule features; two averaged classifiers |
| v5 | **0.30918** | 0.5887 | 0.7258 | 0.537 | Two-part regression |
| v6 | pending | | | | Store, habit, product and fill-up features for the regressors; expected-F1 labels |

Private leaderboard: to be added after the competition closes.

**Measured on the four validation folds:**
- **v3:** tuning on three folds and scoring the fourth raised F1 from 0.498 to 0.508, and F1 rose on every fold.
- **v4:** F1 went from 0.508 to 0.513.
- **v5:** fuel RMSE went from 0.5978 to 0.5970, better on every fold, and non-fuel from 0.7398 to 0.7390.
- **v6:** fuel RMSE went from 0.5970 to 0.5957 and non-fuel from 0.7390 to 0.7381, both better on every fold. The expected-F1 rule scored F1 0.5139, better on three folds of four, against 0.5127 for biases tuned on the other three folds and 0.5003 for argmax. Together that is worth about +0.0015 on the leaderboard formula.

**Tried without a reliable gain:**
- **Training data:** recency-weighting snapshots, dropping early snapshots, adding mid-month cutoffs.
- **Label choice:** matching the predicted class mix to the latest labelled quarter.
- **Rare-class weighting during training:** F1 0.506. It overlaps with the class biases.
- **Model variants:** averaging 3 seeds (0.512), an extra-trees GBDT or a LightGBM random forest in the ensemble (0.511 at best), deeper or shallower trees (0.512 at best).
- **Feature selection:** keeping the top 150 or top 100 features (0.509 and 0.510).
- **Lapse-history features:** such as the longest past gap and past return rate (0.507). They predict inactivity well on their own, but recency and gap features already carry that signal.
- **Adoption features:** categories tried recently, and how widely each category sells at the customer's main store (0.508).
- **The `x_` features in the classifier:** log loss 1.2892 against 1.2895 without them, and expected-F1 0.512 against 0.514.
- **Stacking per-category outcomes:** out-of-fold predictions of 20 auxiliary targets that decide the label (any purchase, fuel growth, each category's growth or adoption) as classifier features. F1 fell on the first two folds (0.502 and 0.481 against 0.507 and 0.489). The out-of-fold predictions for training rows share their outcome quarter with the models that made them, so they look more reliable in training than they are at the test cutoff.
- **Label history:** each customer's actual label for the quarters that ended 3 and 6 months before the cutoff (no gain for either model).
- **Registration cohort from the ID:** IDs above about 4,800 follow registration order; lower IDs are members from before the data starts. Inactivity differs between the two groups at equal tenure, but neither model improved.
- **Decision rule variants:** re-estimating class priors on the unlabelled fold (EM) (F1 0.463), calibrating the probabilities before the expected-F1 step (0.513), blending a binary "any purchase" model into the Inactivity probability (0.514).
- **Regression settings:** 15 or 63 leaves, minimum leaf size 200, 50% feature subsampling, learning rate 0.01; all within 0.0005 RMSE of the chosen settings.

## Reproducibility and error handling

- **Seeds and repeat runs.** Seeds are fixed, including the order in which `decide` visits customers, and a clean rebuild with `cache/` deleted reproduces the submitted file exactly.
- **Fail-fast checks.** The organisers' `label_rules.py` raises an error on amounts with more than six decimals, on unmapped categories and on negative customer targets. `train.py` asserts that the eligible customers at the test cutoff are exactly the `test.csv` IDs.
- **Progress output.** `train.py` prints snapshot build time, per-fold validation scores and timings, the best iteration counts and the final fit time.

## Maintenance and retraining

- **Monthly refresh.** When a new month of transactions arrives, add the newest fully observed cutoff to `TRAIN_CUTOFFS` and rerun `train.py`. Snapshots are cached, so only new cutoffs are built.
- **Watch the class mix.** Among eligible customers, the Inactivity share rose from 7% to 27% over the training period as the population aged. The expected-F1 rule adapts to the class mix it is given, but compare the predicted class mix with each new labelled quarter to catch a model that has fallen behind the shift.

## Files

| File | Purpose |
|---|---|
| `features.py` | Customer-level features at a cutoff (`add_columns`, `build_features`) |
| `train.py` | Snapshots, validation, final fit and submission; model settings and the expected-F1 decision rule |
| `compare_decisions.py` | Compares argmax, tuned class biases and the expected-F1 rule on four validation folds |
| `requirements.txt` | Pinned package versions |
| `Data/` (not committed) | Competition files from Zindi |
