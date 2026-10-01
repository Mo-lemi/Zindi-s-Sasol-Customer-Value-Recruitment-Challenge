"""Tune the Opportunity class biases (CLASS_BIAS and ADOPTION_BIAS in train.py) for weighted F1.

Trains the Opportunity classifiers on four monthly validation folds (cutoffs 2025-06-01 to 2025-09-01;
each fold trains only on snapshots whose outcome window ends by the fold's cutoff) and collects the
validation probabilities. Then it:
  1. estimates the benefit honestly: tunes biases on three folds, scores the fourth, and rotates;
  2. tunes the final biases on all four folds and prints them for train.py.
Usage: python tune_biases.py   (about 12 minutes on a 4-core laptop)
"""
import json
import time

import numpy as np
import pandas as pd

import train as T
from features import add_columns

FOLDS = ['2025-06-01', '2025-07-01', '2025-08-01', '2025-09-01']
GRID = np.arange(-1.5, 1.51, 0.1)
# Each of these classes gets its own bias; all 'New category adoption' classes share one more.
TUNED = ['Stable', 'Inactivity', 'Existing-category growth: Fuel', 'Existing-category growth: Other',
         'Existing-category growth: Beverages', 'Existing-category growth: Food & beverage']


def weighted_f1(y, pred, k):
    """Same as sklearn's f1_score(average='weighted') on integer labels, fast enough for a grid search."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=precision + recall > 0)
    return (f1 * support).sum() / support.sum()


def tune(log_probas, truths, groups, k, rounds=3):
    """Coordinate ascent on additive log-probability biases, one shared value per group of classes.

    Maximises the mean weighted F1 over the given folds of argmax(log p + bias).
    """
    bias = np.zeros(k)
    for _ in range(rounds):
        for group in groups:
            best_value, best_f1 = None, -1
            for value in GRID:
                trial = bias.copy()
                trial[group] = value
                f1 = np.mean([weighted_f1(y, (lp + trial).argmax(1), k) for lp, y in zip(log_probas, truths)])
                if f1 > best_f1:
                    best_value, best_f1 = value, f1
            bias[group] = best_value
    return bias


def main():
    config = json.loads((T.DATA / 'label_config.json').read_text())
    labels = config['opportunity_labels']
    k = len(labels)
    index = {l: i for i, l in enumerate(labels)}
    groups = [[index[c]] for c in TUNED] + [[i for i, l in enumerate(labels) if l.startswith('New')]]

    d = add_columns(T.label_rules.load_transactions(T.DATA / 'train.csv'), config)
    snaps = {c: T.snapshot(d, config, c) for c in T.TRAIN_CUTOFFS}
    log_probas, truths = {}, {}
    for vc in FOLDS:
        t0 = time.time()
        train_cs = [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]
        train = pd.concat([snaps[c] for c in train_cs], ignore_index=True)
        proba, _ = T.fit_opportunity(train, snaps[vc], labels, valid=snaps[vc])
        log_probas[vc] = np.log(proba + 1e-9)
        truths[vc] = snaps[vc].Opportunity.map(index).to_numpy()
        f1 = weighted_f1(truths[vc], proba.argmax(1), k)
        print(f'fold {vc}: argmax F1 {f1:.4f} ({time.time() - t0:.0f}s)', flush=True)

    print('\nHeld-out check, with biases tuned on the other three folds:')
    before, after = [], []
    for vc in FOLDS:
        others = [f for f in FOLDS if f != vc]
        bias = tune([log_probas[f] for f in others], [truths[f] for f in others], groups, k)
        before.append(weighted_f1(truths[vc], log_probas[vc].argmax(1), k))
        after.append(weighted_f1(truths[vc], (log_probas[vc] + bias).argmax(1), k))
        print(f'  {vc}: F1 {before[-1]:.4f} -> {after[-1]:.4f}')
    print(f'  mean:       F1 {np.mean(before):.4f} -> {np.mean(after):.4f}')

    bias = tune(list(log_probas.values()), list(truths.values()), groups, k)
    class_bias = {labels[g[0]]: round(float(bias[g[0]]), 1) for g in groups[:-1]}
    print('\nBiases tuned on all four folds, for train.py:')
    print('CLASS_BIAS =', {label: b for label, b in class_bias.items() if b != 0})
    print('ADOPTION_BIAS =', round(float(bias[groups[-1][0]]), 1))


if __name__ == '__main__':
    main()
