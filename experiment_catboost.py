"""Does blending a CatBoost classifier into the Opportunity probabilities raise weighted F1?

Uses the same four time folds as tune_biases.py (cutoffs 2025-06-01 .. 2025-09-01). For each fold it
trains the current LightGBM pair and a CatBoost classifier, then scores blends of the two:
  - with train.py's current biases (plus Stable -0.1, which the public leaderboard preferred)
  - with biases re-tuned on the other three folds (the honest estimate; blending changes calibration)
Fold probabilities are cached in cache/probs/, so a rerun only redoes the (fast) blending.

Needs the snapshot cache from `python train.py`, and `pip install catboost`.
Usage: python experiment_catboost.py            (roughly 30-60 min the first time, seconds after)
"""
import json
import time

import numpy as np
import pandas as pd

import train as T
from tune_biases import FOLDS, TUNED, tune, weighted_f1

WEIGHTS = [0.0, 0.25, 0.33, 0.5, 0.67, 1.0]
PROBS = T.CACHE / 'probs'


def fold_probs(vc, snaps, labels):
    """LightGBM-pair and CatBoost probabilities for one fold, cached."""
    base_path, cb_path = PROBS / f'lgb_{vc}.npy', PROBS / f'cb_{vc}.npy'
    iter_path = PROBS / f'cb_{vc}_iter.json'
    train_cs = [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]
    train = pd.concat([snaps[c] for c in train_cs], ignore_index=True)
    valid = snaps[vc]
    index = {l: i for i, l in enumerate(labels)}
    if not base_path.exists():
        t0 = time.time()
        base, _ = T.fit_opportunity(train, valid, labels, valid=valid)
        np.save(base_path, base)
        print(f'  {vc}: LightGBM pair {time.time() - t0:.0f}s', flush=True)
    if not cb_path.exists():
        t0 = time.time()
        cols = T.model_cols(train)
        cb, best = T.fit_catboost(train[cols], train.Opportunity.map(index).to_numpy(), valid[cols], len(labels),
                                  valid=(valid[cols], valid.Opportunity.map(index).to_numpy()))
        np.save(cb_path, cb)
        iter_path.write_text(json.dumps({'best_iteration': best}))
        print(f'  {vc}: CatBoost {time.time() - t0:.0f}s (best iteration {best})', flush=True)
    return (np.load(base_path), np.load(cb_path), valid.Opportunity.map(index).to_numpy(),
            json.loads(iter_path.read_text())['best_iteration'])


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
    base, cb, truth, best_iters = {}, {}, {}, []
    for vc in FOLDS:
        base[vc], cb[vc], truth[vc], it = fold_probs(vc, snaps, labels)
        best_iters.append(it)

    def lp(vc, w):
        return np.log((1 - w) * base[vc] + w * cb[vc] + 1e-9)

    print(f'\nCatBoost alone, argmax F1 per fold: '
          + ', '.join(f'{weighted_f1(truth[vc], cb[vc].argmax(1), k):.4f}' for vc in FOLDS))
    print('LightGBM alone, argmax F1 per fold: '
          + ', '.join(f'{weighted_f1(truth[vc], base[vc].argmax(1), k):.4f}' for vc in FOLDS))

    print('\nWeighted F1 by CatBoost weight (0 = your current model):')
    print(f'{"weight":>6s} {"fixed biases":>13s} {"re-tuned (held-out)":>20s}   per-fold held-out')
    results = {}
    for w in WEIGHTS:
        f_fixed = np.mean([weighted_f1(truth[vc], (lp(vc, w) + fixed).argmax(1), k) for vc in FOLDS])
        held = []
        for vc in FOLDS:
            others = [f for f in FOLDS if f != vc]
            b = tune([lp(f, w) for f in others], [truth[f] for f in others], groups, k)
            held.append(weighted_f1(truth[vc], (lp(vc, w) + b).argmax(1), k))
        results[w] = np.array(held)
        print(f'{w:6.2f} {f_fixed:13.4f} {np.mean(held):20.4f}   ' + ' '.join(f'{h:.4f}' for h in held), flush=True)

    base_held = results[0.0]
    best_w = max(WEIGHTS[1:], key=lambda w: results[w].mean())
    gain = results[best_w].mean() - base_held.mean()
    wins = int((results[best_w] > base_held).sum())
    print(f'\nBest weight {best_w}: held-out F1 {base_held.mean():.4f} -> {results[best_w].mean():.4f} '
          f'({gain:+.4f}), better on {wins} of {len(FOLDS)} folds')
    print(f'Leaderboard effect is about 0.4 x the F1 gain: {0.4 * gain:+.4f}')

    if gain >= 0.003 and wins >= 3:
        b = tune([lp(f, best_w) for f in FOLDS], [truth[f] for f in FOLDS], groups, k)
        print(f'\nVERDICT: worth submitting. Next:\n  python train.py --cat-weight {best_w}')
        print('Biases re-tuned for this blend on all four folds (for make_variants.py):')
        flags = []
        for name, g in zip(TUNED + ['Adoption'], groups):
            key = name.replace('Existing-category growth: ', 'Growth: ').replace('Food & beverage', 'Food')
            flags.append(f'--bias "{key}={b[g[0]]:.1f}"')
        print(f'  python make_variants.py --version v5_cb{round(100 * best_w)} --name cb-tuned ' + ' '.join(flags))
    else:
        print('\nVERDICT: not a reliable gain (need about +0.003 and better on 3 of 4 folds). Don\'t submit.')
    print(f'(CatBoost best iterations per fold: {best_iters})')


if __name__ == '__main__':
    main()