"""Snapshot training pipeline for the Sasol Customer Value challenge.

Builds labelled monthly snapshots with the organisers' label_rules.py, validates on
held-out cutoffs, then refits on every snapshot and predicts the 2025-12-01 cutoff.
Usage: python train.py [--version v5|v7] [--no-submit]
  v5 (default): the best public score. v7: v5 plus extra regressor features (same Opportunity labels).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).parent
DATA = ROOT / 'Data'
sys.path.insert(0, str(DATA))
from Data import label_rules # noqa: E402
from features import add_columns, build_features  # noqa: E402

SEED = 42
TEST_CUTOFF = '2025-12-01'
TRAIN_CUTOFFS = [str(d.date()) for d in pd.date_range('2024-06-01', '2025-09-01', freq='MS')]
VAL_CUTOFFS = ['2025-08-01', '2025-09-01']
CACHE = ROOT / 'cache'
X_MAX_FUEL, X_MAX_NONFUEL = 0.740, 0.816

REG_PARAMS = dict(objective='regression', learning_rate=0.02, num_leaves=31, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
                  n_estimators=3000, random_state=SEED, verbose=-1)
CLF_PARAMS = dict(objective='multiclass', learning_rate=0.03, num_leaves=31, min_child_samples=30,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  n_estimators=3000, random_state=SEED, verbose=-1)
# The Opportunity probabilities average two classifiers: the one above and a more regularised one
CLF_CONFIGS = [CLF_PARAMS, dict(CLF_PARAMS, learning_rate=0.02, min_child_samples=300, colsample_bytree=0.3)]
# Optional CatBoost classifier blended into the Opportunity probabilities (python train.py --cat-weight 0.5).
# A different learner (symmetric trees, ordered boosting) makes different errors than LightGBM.
CAT_PARAMS = dict(loss_function='MultiClass', iterations=3000, learning_rate=0.06, depth=6, l2_leaf_reg=3.0,
                  random_seed=SEED, thread_count=-1, verbose=0)
# Extra feature groups from features.py and the regressors that use them, per version. v7: on four validation
# folds the past-growth group (hr_) lowered fuel RMSE on every fold, and hr_ + bg_ + tm_ lowered non-fuel RMSE,
# but the public leaderboard scored v7 below v5. The Opportunity classifier uses none of them in either version:
# they made its validation F1 worse.
EXTRA_PREFIXES = ('bg_', 'hr_', 'tm_', 'stk_')  # stk_ = stacked regression outputs, classifier only
REG_EXTRA = {'v5': {'CLV_fuel': (), 'CLV_nonfuel': ()},
             'v7': {'CLV_fuel': ('hr_',), 'CLV_nonfuel': ('hr_', 'bg_', 'tm_')}}


# Additive log-probability biases: weighted F1 rewards predicting the smaller classes more often than
# argmax does. Tuned by coordinate ascent on validation probabilities from the 2025-06..09 cutoffs;
# tuning on three folds and scoring the fourth raised F1 from 0.500 (argmax) to 0.513.
CLASS_BIAS = {'Stable': -0.3, 'Inactivity': -0.3, 'Existing-category growth: Other': 0.2,
              'Existing-category growth: Beverages': 0.7, 'Existing-category growth: Food & beverage': 0.5}
ADOPTION_BIAS = 1.0  # shared by every 'New category adoption' class


def decide(proba, labels):
    bias = np.array([CLASS_BIAS.get(l, ADOPTION_BIAS if l.startswith('New') else 0.0) for l in labels])
    return np.array(labels)[(np.log(proba + 1e-9) + bias).argmax(1)]


def snapshot(d, config, cutoff, labelled=True):
    path = CACHE / f'snap_{cutoff}.pkl'
    if path.exists():
        return pd.read_pickle(path)
    if labelled:
        raw = label_rules.raw_labels(d, cutoff, config)
        ids = raw.ID.to_numpy()
    else:
        ids = label_rules.eligible_ids(d, cutoff, config['minimum_historical_transactions'])
    snap = build_features(d, cutoff, ids, config).reset_index()
    snap['cutoff'] = cutoff
    if labelled:
        z = label_rules.transform(raw, config)
        snap = snap.merge(z, on='ID')
    CACHE.mkdir(exist_ok=True)
    snap.to_pickle(path)
    return snap


def feature_cols(df):
    return [c for c in df.columns if c not in ('ID', 'cutoff', 'CLV_fuel', 'CLV_nonfuel', 'Opportunity')]


def model_cols(df, extra=()):
    """The v5 features plus the extra groups named in `extra`, in the snapshot's column order."""
    return [c for c in feature_cols(df) if not c.startswith(EXTRA_PREFIXES) or c.startswith(extra)]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# Iterations for the stacking regressors (the v5 final fit's n_iter), fixed so no early-stopping data is needed
STACK_ITERS = {'CLV_fuel_any': 332, 'CLV_fuel_pos': 383, 'CLV_nonfuel_any': 374, 'CLV_nonfuel_pos': 552}


def regression_parts(train, frames, version='v5'):
    """Fit the two-part regressors on train; return, per frame, P(any spend), E[value | spend] and their product."""
    out = [{} for _ in frames]
    for target in ('CLV_fuel', 'CLV_nonfuel'):
        cols = model_cols(train, REG_EXTRA[version][target])
        pos = (train[target] > 0).to_numpy()
        clf = lgb.LGBMClassifier(**dict(REG_PARAMS, objective='binary', n_estimators=STACK_ITERS[f'{target}_any']))
        reg = lgb.LGBMRegressor(**dict(REG_PARAMS, n_estimators=STACK_ITERS[f'{target}_pos']))
        clf.fit(train[cols], pos)
        reg.fit(train[cols][pos], train[target][pos])
        name = 'stk_' + target[4:]
        for o, f in zip(out, frames):
            p, v = clf.predict_proba(f[cols])[:, 1], np.clip(reg.predict(f[cols]), 0, None)
            o[f'{name}_any'], o[f'{name}_pos'], o[name] = p, v, p * v
    return out


def add_stack_features(train, frames, version='v5', n_splits=5):
    """Add the regression outputs as stk_* features for the Opportunity classifier.

    Training rows get out-of-fold values (folds grouped by customer, so no customer predicts itself);
    the other frames (validation or test) get values from regressors fitted on all of train.
    """
    from sklearn.model_selection import GroupKFold
    train = train.copy()
    oof = {}
    for fit_idx, hold_idx in GroupKFold(n_splits).split(train, groups=train.ID):
        parts = regression_parts(train.iloc[fit_idx], [train.iloc[hold_idx]], version)[0]
        for k, v in parts.items():
            oof.setdefault(k, np.zeros(len(train)))[hold_idx] = v
    full = regression_parts(train, frames, version)
    frames = [f.copy() for f in frames]
    for k, v in oof.items():
        train[k] = v
        for f, parts in zip(frames, full):
            f[k] = parts[k]
    return train, frames


def fit_predict(train, test, labels, n_iter=None, valid=None, version='v5', cat_weight=0.0):
    """Fit the regression and Opportunity models; returns predictions and best iterations."""
    preds, iters = {}, {}

    def n_est(key):
        return n_iter[key] if n_iter else REG_PARAMS['n_estimators']

    for target in ('CLV_fuel', 'CLV_nonfuel'):
        # Two-part model, since about 30% of targets are exactly zero: P(any spend) x expected value given
        # some spend. Beat a single regressor on all four folds for fuel (4-fold RMSE 0.5978 -> 0.5970).
        cols = model_cols(train, REG_EXTRA[version][target])
        X, Xt = train[cols], test[cols]
        y_t, pos = train[target], train[target] > 0
        any_key, pos_key = f'{target}_any', f'{target}_pos'
        clf = lgb.LGBMClassifier(**dict(REG_PARAMS, objective='binary', n_estimators=n_est(any_key)))
        reg = lgb.LGBMRegressor(**dict(REG_PARAMS, n_estimators=n_est(pos_key)))
        kw_clf, kw_reg = {}, {}
        if valid is not None:
            Xv, yv = valid[cols], valid[target]
            kw_clf = dict(eval_set=[(Xv, yv > 0)], callbacks=[lgb.early_stopping(200, verbose=False)])
            kw_reg = dict(eval_set=[(Xv[yv > 0], yv[yv > 0])], callbacks=[lgb.early_stopping(200, verbose=False)])
        clf.fit(X, pos, **kw_clf)
        reg.fit(X[pos], y_t[pos], **kw_reg)
        preds[target] = clf.predict_proba(Xt)[:, 1] * np.clip(reg.predict(Xt), 0, None)
        iters[any_key] = clf.best_iteration_ or clf.n_estimators
        iters[pos_key] = reg.best_iteration_ or reg.n_estimators
    preds['proba'], clf_iters = fit_opportunity(train, test, labels, n_iter, valid, cat_weight)
    iters.update(clf_iters)
    preds['Opportunity'] = decide(preds['proba'], labels)
    return preds, iters


def fit_catboost(X, y, Xt, k, n_iter=None, valid=None):
    """CatBoost class probabilities over all k classes. valid=(Xv, yv) turns on early stopping."""
    from catboost import CatBoostClassifier  # imported here so v5 runs without catboost installed
    params = dict(CAT_PARAMS, iterations=n_iter or CAT_PARAMS['iterations'])
    model = CatBoostClassifier(**params)
    kw = {}
    if valid is not None:
        Xv, yv = valid
        seen = np.isin(yv, np.unique(y))  # CatBoost rejects eval labels that never occur in training
        kw = dict(eval_set=(Xv[seen], yv[seen]), early_stopping_rounds=200, use_best_model=True)
    model.fit(X, y, **kw)
    proba = np.zeros((len(Xt), k))
    proba[:, np.asarray(model.classes_).astype(int)] = model.predict_proba(Xt)
    best = (model.get_best_iteration() or 0) + 1 if valid is not None else params['iterations']
    return proba, best


def fit_opportunity(train, test, labels, n_iter=None, valid=None, cat_weight=0.0):
    """Average the class probabilities of the CLF_CONFIGS classifiers, optionally blended with CatBoost
    (weight cat_weight); returns probabilities and iterations. Uses stk_ features when present."""
    cols = model_cols(train, ('stk_',))
    X, Xt = train[cols], test[cols]
    index = {l: i for i, l in enumerate(labels)}
    proba = np.zeros((len(Xt), len(labels)))
    iters = {}
    for j, clf_params in enumerate(CLF_CONFIGS):
        key = f'Opportunity_{j}'
        params = dict(clf_params, n_estimators=n_iter[key] if n_iter else clf_params['n_estimators'],
                      num_class=len(labels))
        m = lgb.LGBMClassifier(**params)
        kw = {}
        if valid is not None:
            kw = dict(eval_set=[(valid[cols], valid.Opportunity.map(index))],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        m.fit(X, train.Opportunity.map(index), **kw)
        proba[:, m.classes_] += m.predict_proba(Xt) / len(CLF_CONFIGS)
        iters[key] = m.best_iteration_ or params['n_estimators']
    if cat_weight > 0:
        y = train.Opportunity.map(index).to_numpy()
        vk = None if valid is None else (valid[cols], valid.Opportunity.map(index).to_numpy())
        cb, iters['Opportunity_cb'] = fit_catboost(X, y, Xt, len(labels),
                                                   n_iter['Opportunity_cb'] if n_iter else None, vk)
        proba = (1 - cat_weight) * proba + cat_weight * cb
    return proba, iters


def score(truth, pred):
    r_f = rmse(truth.CLV_fuel, pred['CLV_fuel'])
    r_n = rmse(truth.CLV_nonfuel, pred['CLV_nonfuel'])
    f1 = f1_score(truth.Opportunity, pred['Opportunity'], average='weighted')
    return dict(score=round(leaderboard_score(r_f, r_n, f1), 4),
                rmse_fuel=round(r_f, 4), rmse_nonfuel=round(r_n, 4), f1=round(f1, 4))


def leaderboard_score(rmse_fuel, rmse_nonfuel, f1):
    """Zindi multi-metric score: RMSEs normalised by the starter notebook's RMSE (x_max).

    The x_max values were inferred from leaderboard sub-scores (Zindi discussion 34991)
    and reproduce the public score to 9 decimal places.
    """
    return 0.3 * (1 - rmse_fuel / X_MAX_FUEL) + 0.3 * (1 - rmse_nonfuel / X_MAX_NONFUEL) + 0.4 * f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-submit', action='store_true')
    ap.add_argument('--version', choices=sorted(REG_EXTRA), default='v5')
    ap.add_argument('--cat-weight', type=float, default=0.0, help='CatBoost share of Opportunity probabilities')
    ap.add_argument('--stack', action='store_true', help='feed regression outputs to the Opportunity classifier')
    args = ap.parse_args()
    tag = args.version + (f'_cb{round(100 * args.cat_weight)}' if args.cat_weight > 0 else '') + ('_stk' if args.stack else '')
    config = json.loads((DATA / 'label_config.json').read_text())
    labels = config['opportunity_labels']

    t0 = time.time()
    d = add_columns(label_rules.load_transactions(DATA / 'train.csv'), config)
    snaps = {c: snapshot(d, config, c) for c in TRAIN_CUTOFFS}
    print(f'Built {len(snaps)} snapshots, {sum(map(len, snaps.values()))} rows in {time.time() - t0:.0f}s')

    iters_seen = []
    for vc in VAL_CUTOFFS:
        vt = pd.Timestamp(vc)
        train_cs = [c for c in TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= vt]
        train = pd.concat([snaps[c] for c in train_cs], ignore_index=True)
        val = snaps[vc]
        base = {'CLV_fuel': val.fuel_litres_prevq.pipe(np.log1p) / config['normalization']['CLV_fuel'],
                'CLV_nonfuel': val.nonfuel_prevq.clip(lower=0).pipe(np.log1p) / config['normalization']['CLV_nonfuel'],
                'Opportunity': np.full(len(val), 'Stable')}
        t0 = time.time()
        if args.stack:
            train, (val,) = add_stack_features(train, [val], args.version)
        preds, iters = fit_predict(train, val, labels, valid=val, version=args.version, cat_weight=args.cat_weight)
        iters_seen.append(iters)
        print(f'[val {vc}] train cutoffs {train_cs[0]}..{train_cs[-1]} ({len(train)} rows, {time.time() - t0:.0f}s)')
        print(f'  baseline (last quarter / Stable): {score(val, base)}')
        print(f'  lightgbm:                         {score(val, preds)}  iters={iters}')

    if args.no_submit:
        return
    n_iter = {k: int(np.mean([i[k] for i in iters_seen]) * 1.1) for k in iters_seen[0]}
    train = pd.concat(snaps.values(), ignore_index=True)
    test = snapshot(d, config, TEST_CUTOFF, labelled=False)
    ids = pd.read_csv(DATA / 'test.csv', dtype=str).ID
    assert set(ids) == set(test.ID), 'test IDs differ from eligible customers at cutoff'
    t0 = time.time()
    if args.stack:
        train, (test,) = add_stack_features(train, [test], args.version)
    preds, _ = fit_predict(train, test, labels, n_iter=n_iter, version=args.version, cat_weight=args.cat_weight)
    print(f'Final fit on {len(train)} rows in {time.time() - t0:.0f}s')
    # Raw outputs for make_variants.py: re-deciding labels or rescaling needs no refit
    pd.to_pickle({'ID': test.ID.to_numpy(), 'labels': list(labels), 'proba': preds['proba'],
                  'CLV_fuel': preds['CLV_fuel'], 'CLV_nonfuel': preds['CLV_nonfuel']},
                 CACHE / f'test_preds_{tag}.pkl')
    sub = pd.DataFrame({'ID': test.ID, 'CLV_fuel': preds['CLV_fuel'],
                        'CLV_nonfuel': preds['CLV_nonfuel'], 'Opportunity': preds['Opportunity']})
    sub = sub.set_index('ID').loc[ids].reset_index()
    out = ROOT / 'submissions'
    out.mkdir(exist_ok=True)
    path = out / f'submission_{tag}.csv'
    sub.to_csv(path, index=False)
    print(f'Wrote {path} ({len(sub)} rows)  n_iter={n_iter}')
    print(sub.Opportunity.value_counts(normalize=True).round(3).to_string())


if __name__ == '__main__':
    main()