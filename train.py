"""Snapshot training pipeline for the Sasol Customer Value challenge.

Builds labelled monthly snapshots with the organisers' label_rules.py, validates on
held-out cutoffs, then refits on every snapshot and predicts the 2025-12-01 cutoff.
Usage: python train.py [--no-submit]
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
import label_rules  # noqa: E402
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


def decide(proba, labels, max_passes=20):
    """Choose the labels that maximise the expected weighted F1 of the whole prediction set.

    Weighted F1 is sum_k n_k * 2 TP_k / (n_k + m_k) / N, where n_k is the true count of class k and m_k the
    predicted count. Plugging in n_k = sum_i p_ik and TP_k = sum of p_ik over customers labelled k, each
    customer in turn moves to the label that most increases this estimate, until no label changes. This
    predicts the smaller classes more often than argmax does, and adapts to the class mix of the set being
    labelled; on four validation folds it beat per-class biases tuned on the other folds (F1 0.514 vs 0.513).
    """
    n_cust, k = proba.shape
    n = proba.sum(0)
    pred = proba.argmax(1)
    m = np.bincount(pred, minlength=k).astype(float)
    tp = np.bincount(pred, weights=proba[np.arange(n_cust), pred], minlength=k)
    order = np.random.RandomState(SEED).permutation(n_cust)
    for _ in range(max_passes):
        changed = 0
        for i in order:
            old = pred[i]
            m[old] -= 1
            tp[old] -= proba[i, old]
            new = int((n * ((tp + proba[i]) / (n + m + 1) - tp / np.maximum(n + m, 1e-12))).argmax())
            pred[i] = new
            m[new] += 1
            tp[new] += proba[i, new]
            changed += new != old
        if not changed:
            break
    return np.array(labels)[pred]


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


def clf_cols(df):
    """The Opportunity classifier leaves out the x_ features, which only helped the regressors."""
    return [c for c in feature_cols(df) if not c.startswith('x_')]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fit_predict(train, test, labels, n_iter=None, valid=None):
    """Fit the regression and Opportunity models; returns predictions and best iterations."""
    X, Xt = train[feature_cols(train)], test[feature_cols(train)]
    preds, iters = {}, {}

    def n_est(key):
        return n_iter[key] if n_iter else REG_PARAMS['n_estimators']

    for target in ('CLV_fuel', 'CLV_nonfuel'):
        # Two-part model, since about 30% of targets are exactly zero: P(any spend) x expected value given
        # some spend. Beat a single regressor on all four folds for fuel (4-fold RMSE 0.5978 -> 0.5970).
        y_t, pos = train[target], train[target] > 0
        any_key, pos_key = f'{target}_any', f'{target}_pos'
        clf = lgb.LGBMClassifier(**dict(REG_PARAMS, objective='binary', n_estimators=n_est(any_key)))
        reg = lgb.LGBMRegressor(**dict(REG_PARAMS, n_estimators=n_est(pos_key)))
        kw_clf, kw_reg = {}, {}
        if valid is not None:
            Xv, yv = valid[feature_cols(train)], valid[target]
            kw_clf = dict(eval_set=[(Xv, yv > 0)], callbacks=[lgb.early_stopping(200, verbose=False)])
            kw_reg = dict(eval_set=[(Xv[yv > 0], yv[yv > 0])], callbacks=[lgb.early_stopping(200, verbose=False)])
        clf.fit(X, pos, **kw_clf)
        reg.fit(X[pos], y_t[pos], **kw_reg)
        preds[target] = clf.predict_proba(Xt)[:, 1] * np.clip(reg.predict(Xt), 0, None)
        iters[any_key] = clf.best_iteration_ or clf.n_estimators
        iters[pos_key] = reg.best_iteration_ or reg.n_estimators
    preds['proba'], clf_iters = fit_opportunity(train, test, labels, n_iter, valid)
    iters.update(clf_iters)
    preds['Opportunity'] = decide(preds['proba'], labels)
    return preds, iters


def fit_opportunity(train, test, labels, n_iter=None, valid=None):
    """Average the class probabilities of the CLF_CONFIGS classifiers; returns probabilities and iterations."""
    cols = clf_cols(train)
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
    args = ap.parse_args()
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
        preds, iters = fit_predict(train, val, labels, valid=val)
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
    preds, _ = fit_predict(train, test, labels, n_iter=n_iter)
    print(f'Final fit on {len(train)} rows in {time.time() - t0:.0f}s')
    sub = pd.DataFrame({'ID': test.ID, 'CLV_fuel': preds['CLV_fuel'],
                        'CLV_nonfuel': preds['CLV_nonfuel'], 'Opportunity': preds['Opportunity']})
    sub = sub.set_index('ID').loc[ids].reset_index()
    out = ROOT / 'submissions'
    out.mkdir(exist_ok=True)
    sub.to_csv(out / 'submission.csv', index=False)
    print(f'Wrote {out / "submission.csv"} ({len(sub)} rows)  n_iter={n_iter}')
    print(sub.Opportunity.value_counts(normalize=True).round(3).to_string())


if __name__ == '__main__':
    main()
