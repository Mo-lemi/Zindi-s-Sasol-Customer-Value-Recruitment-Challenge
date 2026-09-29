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

Best public leaderboard score: **0.30918** (v5). See [Results](#results).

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
python train.py                 # v5 (default): validation report, then submissions/submission_v5.csv
python train.py --version v7    # v7: v5 plus extra regressor features -> submissions/submission_v7.csv
python train.py --no-submit     # validation report only
python tune_biases.py        # re-derive the Opportunity class biases (optional)
```

| Script | What it does | Run time (clean run) |
|---|---|---|
| `train.py` | Builds the 16 training snapshots and the test snapshot, reports two validation folds, refits on everything and writes the submission | ~13 min per version: snapshots 2, validation folds 8, final fit 3 |
| `tune_biases.py` | Trains the classifiers on four validation folds and tunes the class biases used in `train.py` | ~12 min |

Runs are fully reproducible. Every model uses `random_state=42`, and a clean rebuild reproduces both submitted files, v5 and v7, exactly.

## Pipeline

```mermaid
flowchart LR
    A[train.csv<br/>467,880 line items] --> B[label_rules.load_transactions<br/>exact decimal parsing]
    B --> C[features.add_columns<br/>fuel / in-scope / qualifying flags]
    C --> D{For each cutoff}
    D -->|16 monthly cutoffs<br/>2024-06-01 .. 2025-09-01| E[label_rules.raw_labels<br/>targets for the next 3 months]
    D -->|every cutoff incl. 2025-12-01| F[features.build_features<br/>257 features + 31 regressor-only extras<br/>from data before the cutoff only]
    E --> G[(cache/snap_*.pkl)]
    F --> G
    G --> H[Two-part regressors<br/>CLV_fuel, CLV_nonfuel]
    G --> I[Two averaged classifiers<br/>+ class biases<br/>Opportunity]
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

There are 257 core features per customer and cutoff in `features.py`, used by every model, plus three groups of extras that only the v7 regressors use (see below):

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

## Models

All models are LightGBM with `random_state=42`. Hyperparameters are in `train.py` (`REG_PARAMS`, `CLF_CONFIGS`).

- **Regression (`CLV_fuel`, `CLV_nonfuel`): a two-part model.** About 30% of customers buy nothing in the outcome window, so their target is exactly zero. A binary classifier estimates P(any spend), and a regressor trained only on customers who did spend estimates the normalised amount. The prediction is the product of the two, which is the expected value that minimises RMSE.
- **Classification (`Opportunity`).** Two 17-class classifiers are averaged: the base settings, and a more regularised version with a lower learning rate (0.02 instead of 0.03), a larger minimum leaf size (300 samples instead of 30) and more feature subsampling (30% of features per tree instead of 70%).
- **Choosing the label.** The label is `argmax(log p + bias)`, with one bias per large class and a shared bias for all adoption classes (`CLASS_BIAS`, `ADOPTION_BIAS`). Weighted F1 rewards predicting the smaller classes more often than plain argmax does. The biases move predictions away from Stable and Inactivity and towards the smaller growth and adoption classes. `tune_biases.py` derives them by coordinate ascent on validation probabilities. The competition scores submitted labels with F1, not probabilities, so this is the decision rule for that metric. It isn't the probability thresholding that Zindi rule 4.10 forbids.
- **Iterations.** Validation uses early stopping. The final refit on all 16 snapshots uses the mean best iteration from the validation folds plus 10%.

## Validation and scoring

**Leaderboard score.** Zindi normalises each RMSE by the starter notebook's RMSE (`x_max`) before weighting:

```
score = 0.3·(1 − RMSE_fuel/0.740) + 0.3·(1 − RMSE_nonfuel/0.816) + 0.4·weighted_F1
```

The `x_max` values were inferred from leaderboard sub-scores (Zindi discussion 34991) and reproduce the public score to 9 decimal places. A 0.01 change in either RMSE is worth about as much as a 0.01 change in F1.

**Time-based folds.** A validation fold at cutoff *c* trains only on snapshots whose outcome window ends by *c*, just as the real test cutoff can only learn from the past. Two setups use this:
- **`train.py`** reports folds 2025-08-01 and 2025-09-01. Its F1 is optimistic, because the class biases were tuned on these folds.
- **All experiment decisions** used four folds (2025-06-01 to 2025-09-01), and class-bias gains were measured by tuning on three folds and scoring the fourth. Local gains measured this way have matched public-leaderboard gains closely.

## Results

| Version | Public score | RMSE fuel | RMSE non-fuel | Weighted F1 | Change |
|---|---|---|---|---|---|
| Baseline | 0.024 | 0.691 | 0.930 | 0.113 | Repeat last quarter, predict "Stable" (validation, 2025-09-01) |
| v1 | 0.29996 | 0.593 | 0.727 | 0.519 | Snapshot pipeline, LightGBM |
| v2 | 0.29969 | 0.590 | 0.727 | 0.516 | Quarter-over-quarter, regularity and same-season features; regularised regressor |
| v3 | 0.30476 | 0.590 | 0.727 | 0.528 | Class biases for the `Opportunity` decision |
| v4 | 0.30840 | 0.589 | 0.727 | 0.537 | Growth-rule features; two averaged classifiers |
| v5 | **0.30918** | 0.5887 | 0.7258 | 0.537 | Two-part regression |
| v6 | 0.30742 | 0.5894 | 0.7259 | 0.533 | A separate line of work (other regressor features, a different label rule), not continued |
| v7 | 0.30835 | 0.5891 | 0.7276 | 0.537 | v5 plus regressor-only extras: past growth for fuel; past growth, customer-value and timing for non-fuel |

Private leaderboard: to be added after the competition closes.

**Measured on the four validation folds:**
- **v3:** tuning on three folds and scoring the fourth raised F1 from 0.498 to 0.508, and F1 rose on every fold.
- **v4:** F1 went from 0.508 to 0.513.
- **v5:** fuel RMSE went from 0.5978 to 0.5970, better on every fold, and non-fuel from 0.7398 to 0.7390.
- **v7:** fuel RMSE 0.5970 -> 0.5961 (better on every fold) and non-fuel 0.7390 -> 0.7373 (better on every fold). The public leaderboard disagreed: non-fuel got 0.0018 worse, about two standard deviations of public-set noise against the expected gain. The June-September validation folds probably miss something about store spending in the December-February holiday season, so v5 remains the main submission.

**How noisy is the public leaderboard?** Drawing random 1,650-customer subsets (the public set's size) from validation folds, the difference between two similar models varies by about ±0.0009 in fuel RMSE, ±0.0016 in non-fuel RMSE and ±0.005 in weighted F1 from sampling alone, about ±0.0025 in total score. Changes smaller than that can't be judged from the public score.

**The extra regressor features (v7 only)** are in `features.extra_features`:
- `bg_`: BG/NBD probability that the customer is still active and expected visits in the next 13 weeks, plus Gamma-Gamma expected spend per visit, for all visits, fuel visits and store visits.
- `hr_`: the growth rule applied to the customer's own past, over rolling quarter pairs in the last year: how often fuel spend grew at least 25% and R20, how often it fell by more than 20%, and the mean and spread of quarter-on-quarter change.
- `tm_`: shares of visits in the morning, midday, evening, at weekends and around paydays, the spread of visit hours, and the share of visits on the most common weekday.

**Tried without a reliable gain:**
- **Training data:** recency-weighting snapshots, dropping early snapshots, adding mid-month cutoffs.
- **Label choice:** matching the predicted class mix to the latest labelled quarter.
- **Rare-class weighting during training:** F1 0.506. It overlaps with the class biases.
- **Model variants:** averaging 3 seeds (0.512), an extra-trees GBDT or a LightGBM random forest in the ensemble (0.511 at best), deeper or shallower trees (0.512 at best).
- **Feature selection:** keeping the top 150 or top 100 features (0.509 and 0.510).
- **Lapse-history features:** such as the longest past gap and past return rate (0.507). They predict inactivity well on their own, but recency and gap features already carry that signal.
- **Adoption features:** categories tried recently, and how widely each category sells at the customer's main store (0.508).
- **Extra groups in the classifier:** the `hr_` or `bg_` groups made F1 worse (0.509 and 0.507); promotion and fuel-style features (discounts, diesel share, round-amount fill-ups) helped neither model.
- **A Growth: Fuel specialist:** quantile models of next quarter's fuel growth margin, and a dedicated yes/no model. Both reached the classifier's AUC (about 0.72) but not higher, and blending left F1 unchanged (0.513).
- **Store-category specialists:** long-format models with one row per customer and store category, for growth and for first purchases. Their AUC per class was slightly below the classifier's, and blending left F1 unchanged (0.513).
- **Fewer "Stable" predictions:** cutting the predicted Stable share from about 31% to 23% cost 0.009-0.015 F1 on the recent folds, and a model trained as of December 2024 did not prefer fewer Stable in the holiday quarter either.
- **Correcting the class mix for its trend:** even the true class mix of each fold raised F1 by only 0.0003.
- **Travel features** (from the author's domain knowledge: December travel, January relocation): share of fill-ups away from the home station, road trips (2+ away stations within 48 hours), fill-ups on travel days detected from the data (they pick out Easter, Christmas, school holidays and long weekends), new stations and a falling home-station share. Tested within the holiday quarters (Oct-Dec 2024 cutoffs) and ordinary ones (Jun-Aug 2025), with customers split 5 ways: Growth: Fuel AUC +0.002 in holiday quarters and -0.002 in ordinary ones, the seasonal pattern expected, but too small to matter, and log loss got slightly worse in both.
- **Dec-Feb vs Sep-Nov:** regular customers' fuel spend fell by a median of 15% (43% fell by at least 25%, 26% grew by at least 25%). Holiday travel raises some customers' spend, but commuting stops for most.

## Reproducibility and error handling

- **Seeds and repeat runs.** Seeds are fixed, and a clean rebuild with `cache/` deleted reproduces the submitted v5 and v7 files exactly.
- **Fail-fast checks.** The organisers' `label_rules.py` raises an error on amounts with more than six decimals, on unmapped categories and on negative customer targets. `train.py` asserts that the eligible customers at the test cutoff are exactly the `test.csv` IDs.
- **Progress output.** `train.py` prints snapshot build time, per-fold validation scores and timings, the best iteration counts and the final fit time.

## Maintenance and retraining

- **Monthly refresh.** When a new month of transactions arrives, add the newest fully observed cutoff to `TRAIN_CUTOFFS` and rerun `train.py`. Snapshots are cached, so only new cutoffs are built.
- **Re-tune the biases.** Rerun `tune_biases.py` when the features, models or class mix change, then copy its output into `train.py`.
- **Watch the class mix.** Among eligible customers, the Inactivity share rose from 7% to 27% over the training period as the population aged. A shift that large changes the best biases, so compare the predicted class mix with each new labelled quarter.

## Files

| File | Purpose |
|---|---|
| `features.py` | Customer-level features at a cutoff (`add_columns`, `build_features`) |
| `train.py` | Snapshots, validation, final fit and submission for `--version v5` or `v7`; model settings and class biases |
| `tune_biases.py` | Re-derives the class biases on four validation folds |
| `requirements.txt` | Pinned package versions |
| `Data/` (not committed) | Competition files from Zindi |
