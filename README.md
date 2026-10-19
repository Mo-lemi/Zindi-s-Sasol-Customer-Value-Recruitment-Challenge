# Sasol Customer Value Recruitment Challenge

Solution for the [Zindi Sasol Customer Value Recruitment Challenge](https://zindi.world/competitions/sasol-customer-value-recruitment-challenge).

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

Final result: **private leaderboard rank 59**, private score 0.30839 (private pick 2). The best public score was 0.31630 (pick 1), rank 1 at one point. The bias choices tuned on the public leaderboard didn't carry over to the private set; see [Results](#results) and [Lessons from the private leaderboard](#lessons-from-the-private-leaderboard).

## Quick start

Tested with Python 3.13.14 on Windows 11 (Intel Core i5-1035G1, 4 cores / 8 threads, 20 GB RAM, no GPU). Ran with 8 threads (LightGBM's default, all logical cores); a different thread count can change predictions slightly.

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

**Final submission.** `train.py` also saves the raw test predictions (`cache/test_preds_v5.pkl`). The two files selected for the private leaderboard apply test-quarter decision biases to them: three changes in pick 1 and two in pick 2 (see [Test-quarter adjustments](#test-quarter-adjustments)). Only the `Opportunity` labels change; the `CLV_fuel` and `CLV_nonfuel` columns are v5's.

```bash
python train.py
python make_variants.py --pick 1
# -> submissions/var_v5_i-05-g02.csv   (private pick 1: Stable -0.1, Inactivity -0.5, Growth: Fuel +0.2)
python make_variants.py --pick 2
# -> submissions/var_v5_gfuel-p02.csv  (private pick 2: Stable -0.1, Growth: Fuel +0.2; Inactivity left at -0.3)
```

The picks' biases are in `PICKS` in `make_variants.py`. `--pick 1` is the same as `--name i-05-g02 --bias Stable=-0.1 --bias Inactivity=-0.5 --bias "Growth: Fuel=0.2"`.

`make_variants.py` rewrites the labels and optionally rescales the regression columns in seconds, without refitting. Run with only `--name`, it reproduces `submission_v5.csv` exactly and says so, as a check. Every file it writes is logged in `submissions/variants_log.csv`, with a blank column for the public score.

**Experiments** (optional; none changes the submission):

```bash
python holiday_check.py          # does Dec-Feb need different biases or regression levels?
pip install catboost
python experiment_catboost.py    # CatBoost blended into the Opportunity classifier
python experiment_stacking.py    # regression outputs as classifier features
python experiment_classifier.py  # a higher-capacity third classifier in the Opportunity ensemble
python experiment_nonfuel.py     # non-fuel variants on the ordinary folds and the holiday fold
python experiment_nonfuel.py --final st_site   # test-set probe: pick 1 with only CLV_nonfuel replaced
```

| Script | What it does | Run time (clean run) |
|---|---|---|
| `train.py` | Builds the 16 training snapshots and the test snapshot, reports two validation folds, refits on everything and writes the submission | ~13 min per version: snapshots 2, validation folds 8, final fit 3 |
| `tune_biases.py` | Trains the classifiers on four validation folds and tunes the class biases used in `train.py` | ~12 min |
| `make_variants.py` | Writes a submission from saved test predictions with changed class biases or regression scales | seconds |
| `holiday_check.py` | Compares a holiday fold (2024-12-01) with nearby ordinary folds: bias delta, per-class F1, regression scale | ~4 min |
| `experiment_catboost.py` | Scores CatBoost/LightGBM blends on the four validation folds; probabilities cached in `cache/probs/` | ~95 min first run, seconds after |
| `experiment_stacking.py` | Scores the classifier with out-of-fold regression outputs as features | ~25 min (reuses the cached LightGBM probabilities) |
| `experiment_classifier.py` | Scores the two-classifier ensemble with a third, higher-capacity classifier added (needs the snapshot cache) | not timed |
| `experiment_nonfuel.py` | Scores non-fuel variants on the four ordinary folds and the 2024-12-01 holiday fold, with bootstrap standard errors; predictions cached in `cache/nonfuel/`. `--final VARIANT` writes a probe file | ~1-1.5 min per variant first run, seconds after; `--final` ~2 min |

Runs are reproducible on the same machine. Every model uses `random_state=42`, and a clean rebuild reproduces `submission_v5.csv` and `submission_v7.csv` exactly, and therefore both private-leaderboard picks, since `make_variants.py` is deterministic given `cache/test_preds_v5.pkl`.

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
    H --> J[submissions/submission_v5.csv<br/>cache/test_preds_v5.pkl]
    I --> J
    J --> K[make_variants.py --pick 1 / 2<br/>test-quarter biases]
    K --> L[submissions/var_v5_*.csv<br/>private picks]
```

**Outputs:**
- `cache/snap_<cutoff>.pkl`: one feature table per cutoff, with targets for the labelled ones. It's rebuilt automatically when missing. Delete `cache/` after changing `features.py`.
- `submissions/submission_<version>.csv`: the submission, one row per ID in `test.csv`, in the same order.
- `cache/test_preds_<version>.pkl`: raw test probabilities and regression predictions, read by `make_variants.py`.
- `submissions/var_<version>_<name>.csv` and `submissions/variants_log.csv`: files written by `make_variants.py`, and their log.
- `cache/nonfuel/` and `submissions/probe_nf_<variant>.csv`: cached fold predictions and store features, and probe files, from `experiment_nonfuel.py`.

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
- **Test-quarter biases.** The final submission changes three biases from the validation-tuned values: Stable −0.3 → −0.1, Inactivity −0.3 → −0.5 and Growth: Fuel 0 → +0.2. Why and how they were chosen is under [Test-quarter adjustments](#test-quarter-adjustments).
- **Optional, off by default:** `--cat-weight W` blends a CatBoost classifier into the Opportunity probabilities, and `--stack` adds out-of-fold regression outputs (`stk_` features) to the classifier. Neither improved validation F1, so neither is used; they're kept so the experiments can be reproduced.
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

Public RMSEs and F1 are the public leaderboard's sub-scores. Private scores were revealed after the competition closed.

| Version | Public score | Private score | RMSE fuel | RMSE non-fuel | Weighted F1 | Change |
|---|---|---|---|---|---|---|
| Baseline | 0.024 | | 0.691 | 0.930 | 0.113 | Repeat last quarter, predict "Stable" (validation, 2025-09-01) |
| v1 | 0.29996 | 0.30647 | 0.593 | 0.727 | 0.519 | Snapshot pipeline, LightGBM |
| v2 | 0.29969 | 0.30915 | 0.590 | 0.727 | 0.516 | Quarter-over-quarter, regularity and same-season features; regularised regressor |
| v3 | 0.30476 | **0.30976** | 0.590 | 0.727 | 0.528 | Class biases for the `Opportunity` decision |
| v4 | 0.30840 | 0.30577 | 0.589 | 0.727 | 0.537 | Growth-rule features; two averaged classifiers |
| v5 | **0.30918** | 0.30639 | 0.5887 | 0.7258 | 0.537 | Two-part regression |
| v6 | 0.30742 | 0.30964 | 0.5894 | 0.7259 | 0.533 | A separate line of work (other regressor features, a different label rule), not continued |
| v7 | 0.30835 | 0.30648 | 0.5891 | 0.7276 | 0.537 | v5 plus regressor-only extras: past growth for fuel; past growth, customer-value and timing for non-fuel |
| v5, Stable −0.1 | 0.30960 | 0.30916 | 0.5887 | 0.7258 | 0.538 | Test-quarter bias for Stable |
| v5, Stable −0.1, Growth: Fuel +0.2 | 0.31385 | 0.30839 | 0.5887 | 0.7258 | 0.548 | Test-quarter bias for Growth: Fuel (private pick 2) |
| v5, Stable −0.1, Growth: Fuel +0.2, Inactivity −0.5 | **0.31630** | 0.30706 | 0.5887 | 0.7258 | **0.555** | Test-quarter bias for Inactivity (private pick 1) |
| Pick 1 with `st_site` non-fuel (probe) | 0.31671 | 0.30819 | 0.5887 | 0.7247 | 0.555 | Store-behaviour features for non-fuel only; missed the pre-set bar, not selected (see below) |

Selected for the private leaderboard: `var_v5_i-05-g02.csv` and `var_v5_gfuel-p02.csv`. Both include the Growth: Fuel shift, the strongest public-leaderboard finding (the private leaderboard didn't confirm it). They differ only in Inactivity (−0.5 vs −0.3), which brackets the likely best value: the public curve peaks sharply at −0.5, which suggests part of that peak is public-set noise. Zindi scores the better of the two picks, so bracketing the uncertainty beats two near-identical files.

Private leaderboard: rank 59 with 0.30839 (pick 2; pick 1 scored 0.30706). The winner scored 0.31556 and 3rd place 0.31457. Of the submitted files, the best private score was v3's 0.30976 among model versions and `var_v5_stable00.csv`'s 0.31029 among the bias variants (v5 with Stable 0; public 0.30852).

### Lessons from the private leaderboard

All of the files below share v5's regression columns; only the `Opportunity` labels differ. The private set (about 3,840 customers) is a better guide than the public one (about 1,650):

| Bias tested | Values | Public score | Private score | Best on private |
|---|---|---|---|---|
| Stable (Growth: Fuel 0) | −0.3 / −0.1 / 0 | 0.30918 / 0.30960 / 0.30852 | 0.30639 / 0.30916 / **0.31029** | 0 (public preferred −0.1) |
| Growth: Fuel (Stable −0.1) | −0.2 / 0 / +0.2 / +0.4 / +0.6 | 0.30819 / 0.30960 / 0.31385 / 0.31212 / 0.30082 | 0.30912 / **0.30916** / 0.30839 / 0.30477 / 0.29730 | 0 (public preferred +0.2) |
| Inactivity (Stable −0.1, Growth: Fuel +0.2) | −0.1 / −0.3 / −0.5 / −0.7 / −0.9 | 0.31011 / 0.31385 / 0.31630 / 0.31038 / 0.30815 | 0.30702 / **0.30839** / 0.30706 / 0.30480 / 0.30099 | −0.3, the validation-tuned value (public preferred −0.5) |
| Growth-class biases (Stable −0.1) | as tuned / lowered by 0.3 / holiday-fold values | 0.30960 / 0.30806 / 0.30641 | 0.30916 / **0.31013** / 0.30685 | lowered (public preferred as tuned) |

- **The public leaderboard pointed the wrong way on every bias it was used to choose.** The private optimum was the validation-tuned value or a value that predicts the large classes more often. Fitting about 16 probes to 1,650 customers fitted their noise. The fuel-price hypothesis behind Growth: Fuel +0.2 got no support.
- **The training-data signal was right, and too cautious.** `holiday_check.py` suggested raising Stable by 0.2 (to −0.1); the private set preferred raising it by 0.3 (to 0). A pick that used only training-data evidence (`var_v5_stable-01.csv`, private 0.30916) would have beaten both selected picks.
- **The store-behaviour features were real.** `probe_nf_st_site.csv` scored 0.30819 on private against pick 1's 0.30706, a gain of 0.0011 (larger than its public gain of 0.0004). The pre-set bar rejected a true improvement; with one noisy public sample, a strict bar trades some real gains for protection against false ones.
- **Regression changes were close to neutral, as validation said.** v7 scored 0.30648 against v5's 0.30639, and the seasonal rescaling (`var_v5_scale-ratio.csv`) 0.30665.
- **The largest unexplained loss is v3 → v4.** v4 (growth-rule features and two averaged classifiers) gained 0.0036 on public and raised held-out F1 from 0.508 to 0.513 on the validation folds, but lost 0.0040 on private. v2, with no biases at all, also beat v5 on private (0.30915). The private sub-scores would show whether this is the `Opportunity` labels, as the bias results suggest.
- **What to do differently:** keep at least one final pick that uses no public-leaderboard tuning; treat a public-leaderboard gain smaller than about twice the noise as unconfirmed; prefer biases that predict the large classes more often when the test period differs from the validation folds.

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
- **CatBoost in the ensemble** (`experiment_catboost.py`): CatBoost alone scored almost exactly what LightGBM did on each fold (for example 0.5094 vs 0.5089 on 2025-09-01), and no blend weight beat LightGBM alone with re-tuned biases (0.5127 held-out; best blend 0.5117). The two learners make the same mistakes, which points to the features, not the algorithm, as the limit.
- **Stacking** (`experiment_stacking.py`): out-of-fold P(any spend), expected spend and their product, for fuel and non-fuel, as classifier features. Held-out F1 fell on all four folds (0.5127 -> 0.5082), and per-class F1 for Stable and Growth: Fuel didn't move. The classifier already gets that information from the same features.
- **Non-fuel investigation** (`experiment_nonfuel.py`). Three competitors were about 0.004 better on public non-fuel RMSE, so non-fuel was re-examined with a stricter gate: a change had to beat v5 on the ordinary folds (2025-06-01 to 2025-09-01) and on the 2024-12-01 holiday fold. The holiday fold rates v7 worse (+0.0031), as the public leaderboard did, while the ordinary folds rate it better; adding v7's groups one at a time puts the blame on `bg_` (+0.0034 on the holiday fold).
  - **Model settings, structure and drift:** non-fuel-specific LightGBM settings, a single regressor instead of the two-part model, a blend of the two, down-weighting older snapshots and training on recent snapshots only all changed RMSE by 0.0007 or less. The holiday fold's over-prediction (mean residual about −0.13) comes mostly from population ageing: store spend fell through 2024 and flattened in 2025.
  - **New store-behaviour features:** `st_` (the customer's store attach rate on fuel visits, store share of baskets, spend per store visit, months and weeks with a store visit) and `site_` (how store-oriented the customer's main site is across all its customers). Together they cut non-fuel RMSE by 0.0019 on the ordinary folds but were 0.0010 worse on the holiday fold (within its noise, and that fold has at most 5.5 months of history for year-long features).
  - **Public probe:** the decision rule was fixed before submitting: adopt the new non-fuel column only if its public non-fuel RMSE reached 0.7242 or lower (v5's 0.7258 minus the 0.0016 noise). `probe_nf_st_site.csv` scored 0.7247: better than v5 by 0.0011, but within noise, so the selected picks keep v5's non-fuel. The fitting path was checked first: run for v5, it reproduces `submission_v5.csv`'s non-fuel column exactly.
- **Dec-Feb vs Sep-Nov:** regular customers' fuel spend fell by a median of 15% (43% fell by at least 25%, 26% grew by at least 25%). Holiday travel raises some customers' spend, but commuting stops for most.

### Test-quarter adjustments

**Why the test quarter might need its own biases.**
- **Growth: Fuel (hypothesis).** `label_rules.py` measures growth in **rands**, fuel included: a customer is Growth: Fuel when next quarter's fuel spend beats the previous quarter's by at least R20 and 25%. A fuel-price change between September-November and December-February would move every customer's rand spend together, and so shift the class mix between Growth: Fuel and Stable. The model can't see future prices, and the competition allows only the provided data, so this hypothesis could only be tested through the Growth: Fuel bias on the public leaderboard.
- **Inactivity (observation, not evidence).** On the 2024-12-01 holiday fold, 16% of customers were Inactive, against 23% on the ordinary folds (`holiday_check.py`). That difference is confounded with population ageing: the Inactivity share rose steadily over the training period as the customer population aged (see [Maintenance and retraining](#maintenance-and-retraining)), so the later ordinary folds would show more Inactivity anyway.

**Where each value comes from.** Stable −0.1 is supported by `holiday_check.py`: tuning the biases separately on the holiday fold and on the ordinary folds gives a Stable delta of +0.2, which takes the validation-tuned −0.3 to −0.1. Inactivity −0.5 and Growth: Fuel +0.2 come from public-leaderboard probes; `holiday_check.py`'s tuned delta was 0.0 for both. The deltas are written to `cache/holiday_check_v5.json`:

| Bias | Holiday-fold delta | Final change | Source of the final value |
|---|---|---|---|
| Stable | +0.2 | −0.3 → −0.1 | `holiday_check.py`; the public leaderboard agreed |
| Growth: Fuel | 0.0 | 0 → +0.2 | Public-leaderboard probes |
| Inactivity | 0.0 | −0.3 → −0.5 | Public-leaderboard probes |

So the only support for Growth: Fuel +0.2 and Inactivity −0.5 is the public-leaderboard probes below, read against the ±0.005 public-set noise. That's one reason private pick 2 keeps Inactivity at its validation-tuned −0.3.

**How.** Only changes with a mechanism behind them were tested, one bias at a time, with the regression columns fixed, and kept only if they moved weighted F1 by clearly more than the ±0.005 public-set noise:

| Growth: Fuel bias (Stable −0.1) | −0.2 | 0 | **+0.2** | +0.4 | +0.6 |
|---|---|---|---|---|---|
| Public weighted F1 | 0.5343 | 0.5378 | **0.5484** | 0.5441 | 0.5158 |

| Inactivity bias (Stable −0.1, Growth: Fuel +0.2) | −0.1 | −0.3 (validation-tuned) | **−0.5** | −0.7 | −0.9 |
|---|---|---|---|---|---|
| Public weighted F1 | 0.5390 | 0.5484 | **0.5545** | 0.5397 | 0.5341 |

| Stable bias | −0.3 (validation-tuned) | **−0.1** | 0 |
|---|---|---|---|
| Public weighted F1, Growth: Fuel 0 | 0.5367 | **0.5378** | 0.5351 |
| Public weighted F1, Growth: Fuel +0.2 | 0.5409 | **0.5484** | |

The Growth: Fuel gain (+0.0106 F1) is about twice the noise, both directions agree, and a quadratic through the top three points peaks at about +0.24, so +0.2 is kept. The Inactivity gain (+0.006) also agrees in both directions, and a quadratic puts its peak at about −0.46. The curve is sharper than a true class-mix shift should produce (+0.006 from −0.3 to −0.5, then −0.015 by −0.7), so part of the −0.5 peak is likely noise; that's why the two private picks bracket −0.3 and −0.5. Stable −0.1 was small on its own (+0.001) but clearly better once Growth: Fuel moved (+0.0075 over −0.3), since the two classes compete for the same customers.

After these, tuning stopped: each further setting fitted to the ~1,650 public customers adds more risk of fitting their noise than it can add in real gain.

**Outcome:** the private leaderboard rejected all three public-leaderboard choices (see [Lessons from the private leaderboard](#lessons-from-the-private-leaderboard)). Stable 0, Growth: Fuel 0 and Inactivity −0.3 scored best on private.

**Tried and rejected on the public leaderboard:**
- **Regression rescaling.** `holiday_check.py` suggested Dec-Feb comes in lower than the model predicts (best scale 0.963 fuel, 0.896 non-fuel on the 2024-12-01 fold). Applying the seasonal ratio (0.978 / 0.972) made fuel RMSE worse (0.5887 -> 0.5892) and non-fuel slightly better (0.7258 -> 0.7256); the raw scales made both worse (0.5910, 0.7301). The full model is already well calibrated; the drift came from the weaker 4-snapshot fold models.
- **All holiday-fold biases at once** (relative to the validation-tuned values: Stable +0.2, the small growth classes +0.4 to +0.8): F1 0.5298, down 0.007. **Lowering** those small growth biases by 0.3 also cost 0.004, so they're already near their best.

## Reproducibility and error handling

- **Seeds and repeat runs.** Seeds are fixed, and a clean rebuild with `cache/` deleted reproduces the submitted v5 and v7 files, and both private-leaderboard picks, exactly on the machine above. LightGBM isn't run with `deterministic=True`, so a machine with a different thread count may differ in the last digits, which can flip a few labels close to a bias boundary.
- **Final file.** `make_variants.py` run without changes checks that it reproduces `submission_<version>.csv` exactly before any variant is trusted, and every variant is logged with its settings.
- **Fail-fast checks.** The organisers' `label_rules.py` raises an error on amounts with more than six decimals, on unmapped categories and on negative customer targets. `train.py` asserts that the eligible customers at the test cutoff are exactly the `test.csv` IDs.
- **Progress output.** `train.py` prints snapshot build time, per-fold validation scores and timings, the best iteration counts and the final fit time.

## Maintenance and retraining

- **Monthly refresh.** When a new month of transactions arrives, add the newest fully observed cutoff to `TRAIN_CUTOFFS` and rerun `train.py`. Snapshots are cached, so only new cutoffs are built.
- **Re-tune the biases.** Rerun `tune_biases.py` when the features, models or class mix change, then copy its output into `train.py`.
- **Watch fuel prices.** Growth: Fuel is defined in rands, so a fuel-price change between two quarters moves customers across the Stable/Growth boundary without any change in behaviour. That was the hypothesis behind the test quarter's Growth: Fuel bias of +0.2, worth about 0.01 public F1; on the private leaderboard the bias cost 0.0008, so the hypothesis got no support here. In production, where fuel prices are known in advance, the price change over the outcome window should be a model feature rather than a manual bias.
- **Holiday quarters.** The public leaderboard preferred a lower Inactivity bias for December-February (about +0.006 F1, close to the ±0.005 noise), but the private leaderboard preferred the validation-tuned −0.3, so there's no evidence of a holiday effect on Inactivity: the one holiday quarter in the training data left the tuned Inactivity bias unchanged, and its lower Inactivity share is confounded with population ageing. With several years of data, the season (outcome window contains December) could be learned directly.
- **Watch the class mix.** Among eligible customers, the Inactivity share rose from 7% to 27% over the training period as the population aged. A shift that large changes the best biases, so compare the predicted class mix with each new labelled quarter.

## Files

| File | Purpose |
|---|---|
| `features.py` | Customer-level features at a cutoff (`add_columns`, `build_features`) |
| `train.py` | Snapshots, validation, final fit and submission for `--version v5` or `v7`; model settings and class biases; saves raw test predictions; optional `--cat-weight` and `--stack` |
| `tune_biases.py` | Re-derives the class biases on four validation folds |
| `make_variants.py` | Final submission step: test-quarter biases (and optional scaling) on saved predictions; `--pick 1` / `--pick 2` write the two private-leaderboard picks |
| `holiday_check.py` | Holiday-fold diagnostic: bias delta, per-class F1 and regression scale |
| `experiment_catboost.py` | CatBoost blend experiment (not used in the submission) |
| `experiment_stacking.py` | Stacking experiment (not used in the submission) |
| `experiment_classifier.py` | Higher-capacity classifier experiment (not used in the submission) |
| `experiment_nonfuel.py` | Non-fuel investigation and probe file (not used in the selected picks) |
| `requirements.txt` | Pinned package versions |
| `Data/` (not committed) | Competition files from Zindi |
