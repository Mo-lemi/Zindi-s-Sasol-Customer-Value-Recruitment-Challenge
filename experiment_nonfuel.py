"""Where does the CLV_nonfuel error come from, and can a validated change reduce it?

Scores non-fuel two-part models on the four ordinary folds (2025-06-01 .. 2025-09-01) and on the
holiday fold (2024-12-01, outcome Dec 2024 - Feb 2025, the only past window like the test quarter).
Each fold trains only on snapshots whose outcome window ends by the fold's cutoff.

Variants (from VARIANTS):
  v5  the submitted non-fuel model
  v7  v5 plus the hr_, bg_ and tm_ features: better on the ordinary folds, worse on the public
      leaderboard. The holiday fold rates it worse too, so that fold is the gate for new ideas.
  mcs*, col05, leaves*  non-fuel-specific LightGBM settings (v5 shares REG_PARAMS with fuel)
  hl*, last*           down-weight (half-life in months) or drop older snapshots, for population drift
  st, site, st_site    new store-behaviour features (customer attach rate, store rhythm; main-site profile)
  single               one regressor on every customer instead of the two-part model
  blend_v5_single      50/50 average of v5 and single
A candidate passes the gate if it beats v5 on the holiday fold and on the ordinary-fold mean;
bootstrap standard errors show whether a difference is larger than noise.
Predictions are cached in cache/nonfuel/, so a rerun only refits new variants. Then prints a
residual breakdown of v5 by segment. Changes nothing used by the submission.

--final VARIANT fits that variant on all 16 snapshots the way train.py does (iterations from the
2025-08-01 and 2025-09-01 folds, plus 10%) and writes submissions/probe_nf_<VARIANT>.csv: private pick 1
(var_v5_i-05-g02.csv) with only CLV_nonfuel replaced. It first checks that the same path reproduces
submission_v5.csv's CLV_nonfuel exactly. Decision rule, fixed before submitting: adopt the new
CLV_nonfuel only if the probe's public non-fuel RMSE is at or below 0.7242 (v5's 0.7258 minus the
0.0016 public-set noise); otherwise keep v5.

Needs the snapshot cache from `python train.py`.
Usage: python experiment_nonfuel.py [--variants v5 v7]
       python experiment_nonfuel.py --final st_site
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import train as T
from features import add_columns
from tune_biases import FOLDS

HOLIDAY = '2024-12-01'
ALL_FOLDS = [HOLIDAY] + FOLDS
TARGET = 'CLV_nonfuel'
OUT = T.CACHE / 'nonfuel'
VARIANTS = {
    'v5': dict(extra=()),
    'v7': dict(extra=('hr_', 'bg_', 'tm_')),
    # v7's feature groups one at a time: does one help on both fold types?
    'v5+hr': dict(extra=('hr_',)),
    'v5+bg': dict(extra=('bg_',)),
    'v5+tm': dict(extra=('tm_',)),
    # Non-fuel-specific settings (v5 shares REG_PARAMS with fuel)
    'mcs100': dict(extra=(), params=dict(T.REG_PARAMS, min_child_samples=100)),
    'mcs200': dict(extra=(), params=dict(T.REG_PARAMS, min_child_samples=200)),
    'mcs1000': dict(extra=(), params=dict(T.REG_PARAMS, min_child_samples=1000)),
    'col05': dict(extra=(), params=dict(T.REG_PARAMS, colsample_bytree=0.5)),
    'leaves15': dict(extra=(), params=dict(T.REG_PARAMS, num_leaves=15)),
    'leaves63': dict(extra=(), params=dict(T.REG_PARAMS, num_leaves=63)),
    # Population drift: down-weight or drop older snapshots (the holiday fold has only 4 to start with)
    'hl3': dict(extra=(), half_life=3),
    'hl6': dict(extra=(), half_life=6),
    'hl12': dict(extra=(), half_life=12),
    'last6': dict(extra=(), last_n=6),
    'last9': dict(extra=(), last_n=9),
    # One regressor on every customer instead of P(any) x E[z | spend]
    'single': dict(extra=(), single=True),
}
NEW_PREFIXES = ('st_', 'site_')  # experimental features, built here and used only by variants that name them
VARIANTS.update({
    'st': dict(extra=(), new=('st_',)),
    'site': dict(extra=(), new=('site_',)),
    'st_site': dict(extra=(), new=('st_', 'site_')),
})
BLENDS = {'blend_v5_single': ('v5', 'single')}  # 50/50 average, computed from cached predictions


def store_features(d, cutoff, ids):
    """Store-behaviour features from the year before the cutoff.

    st_:   the customer's store attach rate (share of fuel baskets with a store item), share of baskets
           with a store item, spend per store visit, months (of 12) and weeks (of 13) with a store visit.
    site_: the customer's main site over the last year, described by all customers' baskets there:
           store share of baskets (last year and last 90 days), store spend per basket, customer count.
    """
    t = pd.Timestamp(cutoff)
    h = d[(d._time < t) & (d._time >= t - pd.Timedelta(days=365))]
    store_row = h.nonfuel & h.qualifying
    h = h.assign(age=((t - h._time).dt.total_seconds() / 86400).to_numpy(), store=store_row,
                 store_amt=h.amt.where(h.nonfuel, 0.0))
    b = h.groupby('TransactionId').agg(ID=('ID', 'first'), loc=('LocationId', 'first'), age=('age', 'min'),
                                       fuel=('is_fuel', 'any'), store=('store', 'any'), store_amt=('store_amt', 'sum'))
    f = pd.DataFrame(index=pd.Index(ids, name='ID'))
    for w in (90, 365):
        bw = b[b.age < w]
        f[f'st_attach_{w}d'] = bw[bw.fuel].groupby('ID').store.mean()
        f[f'st_store_share_{w}d'] = bw.groupby('ID').store.mean()
    sb = b[b.store]
    f['st_spend_per_visit'] = sb.groupby('ID').store_amt.mean()
    f['st_months_12'] = sb.groupby(['ID', (sb.age // 30.44).astype(int)]).size().groupby(level=0).size()
    s13 = sb[sb.age < 91]
    f['st_weeks_13'] = s13.groupby(['ID', (s13.age // 7).astype(int)]).size().groupby(level=0).size()
    f[['st_months_12', 'st_weeks_13']] = f[['st_months_12', 'st_weeks_13']].fillna(0)

    visits = b.groupby(['ID', 'loc']).size().rename('n').reset_index()
    main = visits.sort_values(['ID', 'n'], ascending=[True, False]).drop_duplicates('ID').set_index('ID')['loc']
    b90 = b[b.age < 90]
    site = pd.DataFrame({'site_store_share': b.groupby('loc').store.mean(),
                         'site_store_share_90d': b90.groupby('loc').store.mean(),
                         'site_store_spend_per_basket': b.groupby('loc').store_amt.mean(),
                         'site_customers': b.groupby('loc').ID.nunique()})
    main = main.reindex(f.index)
    f = f.join(site.reindex(main.to_numpy()).set_axis(f.index))
    return f.astype('float64')


def add_new_features(snaps):
    """Merge the st_/site_ features into every snapshot, building and caching them on first use."""
    paths = {c: OUT / f'feats_{c}.pkl' for c in snaps}
    if not all(p.exists() for p in paths.values()):
        config = json.loads((T.DATA / 'label_config.json').read_text())
        t0 = time.time()
        d = add_columns(T.label_rules.load_transactions(T.DATA / 'train.csv'), config)
        OUT.mkdir(parents=True, exist_ok=True)
        for c, path in paths.items():
            if not path.exists():
                store_features(d, c, snaps[c].ID.to_numpy()).to_pickle(path)
        print(f'  built store features in {time.time() - t0:.0f}s', flush=True)
    return {c: snaps[c].merge(pd.read_pickle(paths[c]), left_on='ID', right_index=True, how='left') for c in snaps}


def model_columns(train, spec):
    return [c for c in T.model_cols(train, spec['extra'])
            if not c.startswith(NEW_PREFIXES) or c.startswith(spec.get('new', ()))]


def final_predictions(name, snaps, test):
    """Fit the variant's two-part model on every snapshot, as train.py does, and predict the test cutoff."""
    spec = VARIANTS[name]
    params = spec.get('params', T.REG_PARAMS)
    best = {'any': [], 'pos': []}
    for vc in T.VAL_CUTOFFS:
        train = pd.concat([snaps[c] for c in train_cutoffs(vc)], ignore_index=True)
        val = snaps[vc]
        cols = model_columns(train, spec)
        pos, yv = train[TARGET] > 0, val[TARGET]
        stop = [lgb.early_stopping(200, verbose=False)]
        clf = lgb.LGBMClassifier(**dict(params, objective='binary'))
        clf.fit(train[cols], pos, eval_set=[(val[cols], yv > 0)], callbacks=stop)
        reg = lgb.LGBMRegressor(**params)
        reg.fit(train[cols][pos], train[TARGET][pos], eval_set=[(val[cols][yv > 0], yv[yv > 0])], callbacks=stop)
        best['any'].append(clf.best_iteration_ or clf.n_estimators)
        best['pos'].append(reg.best_iteration_ or reg.n_estimators)
    n_iter = {k: int(np.mean(v) * 1.1) for k, v in best.items()}
    train = pd.concat([snaps[c] for c in T.TRAIN_CUTOFFS], ignore_index=True)
    cols = model_columns(train, spec)
    pos = train[TARGET] > 0
    clf = lgb.LGBMClassifier(**dict(params, objective='binary', n_estimators=n_iter['any']))
    reg = lgb.LGBMRegressor(**dict(params, n_estimators=n_iter['pos']))
    clf.fit(train[cols], pos)
    reg.fit(train[cols][pos], train[TARGET][pos])
    pred = clf.predict_proba(test[cols])[:, 1] * np.clip(reg.predict(test[cols]), 0, None)
    return pd.Series(pred, index=test.ID.to_numpy()), n_iter


def write_probe(name, snaps):
    test = pd.read_pickle(T.CACHE / f'snap_{T.TEST_CUTOFF}.pkl')
    if 'new' in VARIANTS[name]:
        both = add_new_features({**snaps, T.TEST_CUTOFF: test})
        test = both.pop(T.TEST_CUTOFF)
        snaps = both
    v5 = pd.read_csv(T.ROOT / 'submissions' / 'submission_v5.csv', dtype={'ID': str}).set_index('ID')
    check, it = final_predictions('v5', snaps, test)
    gap = float(np.abs(check.loc[v5.index].to_numpy() - v5.CLV_nonfuel.to_numpy()).max())
    print(f'v5 reproduction check: max |difference| from submission_v5.csv CLV_nonfuel = {gap:.2e}  n_iter={it}')
    if gap > 1e-9:
        raise SystemExit('The final-fit path does not reproduce v5; not writing a probe.')
    new, it = final_predictions(name, snaps, test)
    print(f'{name}: n_iter={it}')
    # Read every column as text so ID, CLV_fuel and Opportunity are written back exactly as in pick 1
    pick = pd.read_csv(T.ROOT / 'submissions' / 'var_v5_i-05-g02.csv', dtype=str)
    probe = pick.assign(CLV_nonfuel=new.loc[pick.ID].to_numpy())
    out = T.ROOT / 'submissions' / f'probe_nf_{name}.csv'
    probe.to_csv(out, index=False)
    old = pick.CLV_nonfuel.astype(float).to_numpy()
    print(f'Wrote {out}: pick 1 with CLV_nonfuel from {name}; other columns unchanged')
    print(f'  CLV_nonfuel mean {old.mean():.4f} -> {probe.CLV_nonfuel.mean():.4f}, '
          f'correlation with v5 {np.corrcoef(old, probe.CLV_nonfuel)[0, 1]:.4f}, '
          f'RMS change {np.sqrt(np.mean((old - probe.CLV_nonfuel) ** 2)):.4f}')
    print('Adopt only if its public non-fuel RMSE is at or below 0.7242; otherwise keep v5.')


def train_cutoffs(vc):
    return [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]


def fit_two_part(train, val, cols, params, weight=None):
    """Same two-part model as train.fit_predict: P(any spend) x E[z | spend], early-stopped on the fold."""
    pos, yv = train[TARGET] > 0, val[TARGET]
    w = np.ones(len(train)) if weight is None else weight
    stop = [lgb.early_stopping(200, verbose=False)]
    clf = lgb.LGBMClassifier(**dict(params, objective='binary'))
    clf.fit(train[cols], pos, sample_weight=w, eval_set=[(val[cols], yv > 0)], callbacks=stop)
    reg = lgb.LGBMRegressor(**params)
    reg.fit(train[cols][pos], train[TARGET][pos], sample_weight=w[pos.to_numpy()],
            eval_set=[(val[cols][yv > 0], yv[yv > 0])], callbacks=stop)
    return clf.predict_proba(val[cols])[:, 1], np.clip(reg.predict(val[cols]), 0, None)


def fit_single(train, val, cols, params, weight=None):
    """One regressor on every customer, zeros included; returned as (1, prediction) to match fit_two_part."""
    reg = lgb.LGBMRegressor(**params)
    reg.fit(train[cols], train[TARGET], sample_weight=weight, eval_set=[(val[cols], val[TARGET])],
            callbacks=[lgb.early_stopping(200, verbose=False)])
    pred = np.clip(reg.predict(val[cols]), 0, None)
    return np.ones_like(pred), pred


def paired_se(y, a, b, reps=300, seed=0):
    """Bootstrap standard error of RMSE(b) - RMSE(a), resampling customers."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        diffs.append(T.rmse(y[i], b[i]) - T.rmse(y[i], a[i]))
    return float(np.std(diffs))


def predictions(name, vc, snaps):
    path = OUT / f'{name}_{vc}.npz'
    if path.exists():
        z = np.load(path)
        return z['p'], z['v']
    spec = VARIANTS[name]
    cutoffs = train_cutoffs(vc)[-spec['last_n']:] if 'last_n' in spec else train_cutoffs(vc)
    train = pd.concat([snaps[c] for c in cutoffs], ignore_index=True)
    val = snaps[vc]
    weight = None
    if 'half_life' in spec:  # snapshot weight halves every half_life months back from the newest one
        age = (pd.Timestamp(cutoffs[-1]) - pd.to_datetime(train.cutoff)).dt.days / 30.44
        weight = 0.5 ** (age.to_numpy() / spec['half_life'])
    t0 = time.time()
    fit = fit_single if spec.get('single') else fit_two_part
    cols = [c for c in T.model_cols(train, spec['extra'])
            if not c.startswith(NEW_PREFIXES) or c.startswith(spec.get('new', ()))]
    p, v = fit(train, val, cols, spec.get('params', T.REG_PARAMS), weight)
    print(f'  fitted {name} on {vc} in {time.time() - t0:.0f}s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, p=p, v=v)
    return p, v


def breakdown(val, pred):
    """Share of the squared error by segment, with each segment's size and mean residual."""
    y = val[TARGET].to_numpy()
    r = y - pred
    prevq = val.nonfuel_prevq.to_numpy()
    segments = {
        'true zero': y == 0,
        'true positive': y > 0,
        'no store spend last quarter': prevq <= 0,
        'store spend last quarter': prevq > 0,
        'Inactivity label': val.Opportunity.eq('Inactivity').to_numpy(),
        'growth or adoption label': val.Opportunity.str.contains('growth|adoption').to_numpy(),
    }
    total = np.sum(r ** 2)
    rows = [(name, m.mean(), np.sum(r[m] ** 2) / total, r[m].mean(), np.sqrt(np.mean(r[m] ** 2)))
            for name, m in segments.items()]
    return pd.DataFrame(rows, columns=['segment', 'share_rows', 'share_sq_err', 'mean_resid', 'rmse'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--final', choices=list(VARIANTS), help='write a test-set probe file for this variant')
    args = ap.parse_args()

    snaps = {c: pd.read_pickle(T.CACHE / f'snap_{c}.pkl') for c in T.TRAIN_CUTOFFS}
    if args.final:
        write_probe(args.final, snaps)
        return
    if any('new' in VARIANTS[n] for n in args.variants):
        snaps = add_new_features(snaps)
    scores, preds = {}, {}
    for vc in ALL_FOLDS:
        for name in args.variants:
            p, v = predictions(name, vc, snaps)
            preds[name, vc] = p * v
            scores.setdefault(name, {})[vc] = T.rmse(snaps[vc][TARGET], p * v)
        for name, (a, b) in BLENDS.items():
            if (a, vc) in preds and (b, vc) in preds:
                preds[name, vc] = (preds[a, vc] + preds[b, vc]) / 2
                scores.setdefault(name, {})[vc] = T.rmse(snaps[vc][TARGET], preds[name, vc])

    table = pd.DataFrame(scores).T[ALL_FOLDS]
    table['mean_ordinary'] = table[FOLDS].mean(axis=1)
    print('\nNon-fuel RMSE per fold (holiday fold first):')
    print(table.round(4).to_string())
    if 'v5' in scores:
        diff = table - table.loc['v5']
        print('\nDifference from v5 (negative = better):')
        print(diff.round(4).to_string())
        print('\nBootstrap SE of each difference (a difference beyond ~2 SE is unlikely to be noise):')
        se = pd.DataFrame({vc: {name: paired_se(snaps[vc][TARGET].to_numpy(), preds['v5', vc], preds[name, vc])
                                for name in table.index if name != 'v5'} for vc in ALL_FOLDS})
        print(se.round(4).to_string())
        gate = diff[(diff[HOLIDAY] < 0) & (diff['mean_ordinary'] < 0)].index.tolist()
        print('\nPass the gate (better than v5 on the holiday fold AND on the ordinary-fold mean):', gate or 'none')

        for vc in [HOLIDAY, FOLDS[-1]]:
            print(f'\nv5 residual breakdown, fold {vc} (residual = truth - prediction):')
            print(breakdown(snaps[vc], preds['v5', vc]).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
