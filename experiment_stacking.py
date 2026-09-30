"""Does feeding the regression outputs to the Opportunity classifier raise weighted F1?

The biggest F1 losses are Stable vs Growth: Fuel, which is really "will spending go up?" - the
question the two-part regressors are trained to answer. This adds six stk_* features to the
classifier: P(any spend), expected value given spend, and their product, for fuel and non-fuel.
Training rows get out-of-fold values (5 folds grouped by customer); validation rows get values from
regressors fitted on the whole training set - exactly what the test set will see.

Same four folds and scoring as experiment_catboost.py; reuses its cached LightGBM probabilities in
cache/probs/ as the baseline. New probabilities are cached too, so a rerun takes seconds.
Usage: python experiment_stacking.py          (roughly 40-60 min the first time)
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import train as T
from tune_biases import FOLDS, TUNED, tune, weighted_f1

PROBS = T.CACHE / 'probs'


def fold_probs(vc, snaps, labels):
    base_path, stk_path = PROBS / f'lgb_{vc}.npy', PROBS / f'stk_{vc}.npy'
    train_cs = [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]
    train = pd.concat([snaps[c] for c in train_cs], ignore_index=True)
    valid = snaps[vc]
    if not base_path.exists():
        t0 = time.time()
        np.save(base_path, T.fit_opportunity(train, valid, labels, valid=valid)[0])
        print(f'  {vc}: LightGBM baseline {time.time() - t0:.0f}s', flush=True)
    if not stk_path.exists():
        t0 = time.time()
        train_s, (valid_s,) = T.add_stack_features(train, [valid])
        t1 = time.time()
        np.save(stk_path, T.fit_opportunity(train_s, valid_s, labels, valid=valid_s)[0])
        print(f'  {vc}: stack features {t1 - t0:.0f}s, stacked classifier {time.time() - t1:.0f}s', flush=True)
    index = {l: i for i, l in enumerate(labels)}
    return np.load(base_path), np.load(stk_path), valid.Opportunity.map(index).to_numpy()


def main():
    config = json.loads((T.DATA / 'label_config.json').read_text())
    labels = config['opportunity_labels']
    k = len(labels)
    index = {l: i for i, l in enumerate(labels)}
    groups = [[index[c]] for c in TUNED] + [[i for i, l in enumerate(labels) if l.startswith('New')]]
    fixed = np.array([T.CLASS_BIAS.get(l, T.ADOPTION_BIAS if l.startswith('New') else 0.0) for l in labels])
    fixed[index['Stable']] = -0.1

    PROBS.mkdir(parents=True, exist_ok=True)
    snaps = {c: pd.read_pickle(T.CACHE / f'snap_{c}.pkl') for c in T.TRAIN_CUTOFFS}
    print('Fold probabilities (cached after the first run):')
    base, stk, truth = {}, {}, {}
    for vc in FOLDS:
        base[vc], stk[vc], truth[vc] = fold_probs(vc, snaps, labels)

    variants = {
        'current model': lambda vc: base[vc],
        'stacked': lambda vc: stk[vc],
        '50/50 blend': lambda vc: 0.5 * base[vc] + 0.5 * stk[vc],
    }
    print(f'\n{"variant":14s} {"fixed biases":>13s} {"re-tuned (held-out)":>20s}   per-fold held-out')
    results = {}
    for name, probs in variants.items():
        lp = {vc: np.log(probs(vc) + 1e-9) for vc in FOLDS}
        f_fixed = np.mean([weighted_f1(truth[vc], (lp[vc] + fixed).argmax(1), k) for vc in FOLDS])
        held = []
        for vc in FOLDS:
            others = [f for f in FOLDS if f != vc]
            b = tune([lp[f] for f in others], [truth[f] for f in others], groups, k)
            held.append(weighted_f1(truth[vc], (lp[vc] + b).argmax(1), k))
        results[name] = (np.array(held), lp)
        print(f'{name:14s} {f_fixed:13.4f} {np.mean(held):20.4f}   ' + ' '.join(f'{h:.4f}' for h in held), flush=True)

    # Where does it help? Per-class F1 over all folds pooled, with the fixed biases
    y_all = np.concatenate([truth[vc] for vc in FOLDS])
    print('\nPer-class F1, all folds pooled (fixed biases):')
    print(f'{"class":45s} {"share":>6s} {"current":>8s} {"stacked":>8s}')
    pred = {n: np.concatenate([(results[n][1][vc] + fixed).argmax(1) for vc in FOLDS])
            for n in ('current model', 'stacked')}
    per = {n: f1_score(y_all, p, labels=range(k), average=None, zero_division=0) for n, p in pred.items()}
    share = np.bincount(y_all, minlength=k) / len(y_all)
    for i in np.argsort(-share)[:6]:
        print(f'{labels[i]:45s} {100 * share[i]:6.1f} {per["current model"][i]:8.3f} {per["stacked"][i]:8.3f}')

    base_held = results['current model'][0]
    best = max(['stacked', '50/50 blend'], key=lambda n: results[n][0].mean())
    gain = results[best][0].mean() - base_held.mean()
    wins = int((results[best][0] > base_held).sum())
    print(f'\nBest: {best}: held-out F1 {base_held.mean():.4f} -> {results[best][0].mean():.4f} ({gain:+.4f}), '
          f'better on {wins} of {len(FOLDS)} folds. Leaderboard effect about {0.4 * gain:+.4f}')

    if gain >= 0.003 and wins >= 3:
        b = tune([results[best][1][f] for f in FOLDS], [truth[f] for f in FOLDS], groups, k)
        flags = ' '.join(
            f'--bias "{n.replace("Existing-category growth: ", "Growth: ").replace("Food & beverage", "Food")}={b[g[0]]:.1f}"'
            for n, g in zip(TUNED + ['Adoption'], groups))
        print('\nVERDICT: worth submitting. Next:\n  python train.py --stack')
        if best == '50/50 blend':
            print('  (the 50/50 blend won; send me the output and I\'ll add blending to make_variants)')
        print(f'  python make_variants.py --version v5_stk --name stk-tuned {flags}')
    else:
        print('\nVERDICT: not a reliable gain (need about +0.003 and better on 3 of 4 folds). Don\'t submit.')


if __name__ == '__main__':
    main()