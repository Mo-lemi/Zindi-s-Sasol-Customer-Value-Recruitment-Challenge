"""Does the Dec-Feb test window need different class biases or regression levels than other quarters?

Trains the v5 models on a holiday fold (cutoff 2024-12-01, outcome Dec 2024 - Feb 2025) and on
nearby ordinary folds, each on the same number of preceding snapshots so the models are equally
strong. Then it compares:
  1. class biases tuned on the holiday fold vs the ordinary folds  -> a seasonal bias *delta*
  2. per-class F1 and class mix on the holiday fold
  3. the best multiplicative scale for each regression target      -> a seasonal scale *ratio*

The delta and ratios are what transfer to the test set: the absolute biases of a 4-snapshot model
don't match the full model's, but the seasonal shift between two equally strong models should.
The ordinary folds default to 2025-03 and 2025-04: close to the holiday fold in time, so the
comparison is mostly season rather than the population ageing (Inactivity 7% -> 27%).

Writes cache/holiday_check_<version>.json, which make_variants.py reads.
Usage: python holiday_check.py [--version v5] [--regular 2025-03-01 2025-04-01] [--n-train 4]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import train as T
from features import add_columns
from tune_biases import TUNED, tune, weighted_f1

HOLIDAY = '2024-12-01'


def train_cutoffs(vc, n):
    ok = [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]
    return ok[-n:]


def best_scale(y, p):
    """Multiplier k minimising RMSE of y vs k*p (keeps zero predictions at zero)."""
    return float(np.dot(y, p) / np.dot(p, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', choices=sorted(T.REG_EXTRA), default='v5')
    ap.add_argument('--regular', nargs='+', default=['2025-03-01', '2025-04-01'])
    ap.add_argument('--n-train', type=int, default=4, help='snapshots per fold (holiday fold has only 4)')
    args = ap.parse_args()

    config = json.loads((T.DATA / 'label_config.json').read_text())
    labels = config['opportunity_labels']
    k = len(labels)
    index = {l: i for i, l in enumerate(labels)}
    groups = [[index[c]] for c in TUNED] + [[i for i, l in enumerate(labels) if l.startswith('New')]]
    group_names = TUNED + ['New category adoption (shared)']
    current = np.array([T.CLASS_BIAS.get(l, T.ADOPTION_BIAS if l.startswith('New') else 0.0) for l in labels])

    d = add_columns(T.label_rules.load_transactions(T.DATA / 'train.csv'), config)
    snaps = {c: T.snapshot(d, config, c) for c in T.TRAIN_CUTOFFS}

    folds = {}
    for vc in [HOLIDAY] + args.regular:
        t0 = time.time()
        cs = train_cutoffs(vc, args.n_train)
        train = pd.concat([snaps[c] for c in cs], ignore_index=True)
        val = snaps[vc]
        preds, _ = T.fit_predict(train, val, labels, valid=val, version=args.version)
        folds[vc] = dict(lp=np.log(preds['proba'] + 1e-9), y=val.Opportunity.map(index).to_numpy(),
                         preds=preds, val=val)
        print(f'fold {vc}: trained on {cs[0]}..{cs[-1]} ({len(train)} rows) in {time.time() - t0:.0f}s', flush=True)

    # ---- 1. Class biases: holiday vs ordinary --------------------------------------------------
    hol = folds[HOLIDAY]
    reg = [folds[c] for c in args.regular]
    b_hol = tune([hol['lp']], [hol['y']], groups, k)
    b_reg = tune([f['lp'] for f in reg], [f['y'] for f in reg], groups, k)
    delta = b_hol - b_reg

    print('\n=== Class biases (tuned per fold set; the DELTA is what transfers) ===')
    print(f'{"group":45s} {"holiday":>8s} {"ordinary":>9s} {"delta":>7s} {"current":>8s} {"suggested":>9s}')
    suggested = current.copy()
    for name, g in zip(group_names, groups):
        suggested[g] = np.round(current[g] + delta[g], 1)
        print(f'{name:45s} {b_hol[g[0]]:8.1f} {b_reg[g[0]]:9.1f} {delta[g[0]]:+7.1f} '
              f'{current[g[0]]:8.1f} {suggested[g[0]]:9.1f}')

    def f1_with(bias, f):
        return weighted_f1(f['y'], (f['lp'] + bias).argmax(1), k)

    print('\nHoliday-fold weighted F1 with different biases:')
    print(f'  argmax:                          {f1_with(np.zeros(k), hol):.4f}')
    print(f'  ordinary-tuned biases:           {f1_with(b_reg, hol):.4f}   <- what you do today, in effect')
    print(f'  holiday-tuned (in-sample, optimistic): {f1_with(b_hol, hol):.4f}')
    print('  If holiday-tuned beats ordinary-tuned by > ~0.01, the season changes the best biases.')

    # ---- 2. Per-class breakdown on the holiday fold ---------------------------------------------
    pred_reg = (hol['lp'] + b_reg).argmax(1)
    per_f1 = f1_score(hol['y'], pred_reg, labels=range(k), average=None, zero_division=0)
    true_share = np.bincount(hol['y'], minlength=k) / len(hol['y'])
    pred_share = np.bincount(pred_reg, minlength=k) / len(pred_reg)
    reg_share = np.mean([np.bincount(f['y'], minlength=k) / len(f['y']) for f in reg], axis=0)
    loss = true_share * (1 - per_f1)
    print('\n=== Holiday fold, per class (ordinary-tuned biases), sorted by weighted F1 lost ===')
    print(f'{"class":45s} {"true%":>6s} {"ordin%":>7s} {"pred%":>6s} {"F1":>6s} {"F1 lost":>8s}')
    for i in np.argsort(-loss):
        if true_share[i] == 0 and pred_share[i] == 0:
            continue
        print(f'{labels[i]:45s} {100 * true_share[i]:6.1f} {100 * reg_share[i]:7.1f} {100 * pred_share[i]:6.1f} '
              f'{per_f1[i]:6.3f} {loss[i]:8.4f}')
    print('true% = holiday class mix, ordin% = ordinary folds\' mix, pred% = what the model predicts.')
    print('Big true% vs ordin% gaps are the seasonal shift; big pred% vs true% gaps are where biases are off.')

    # ---- 3. Regression level ------------------------------------------------------------------
    print('\n=== Regression: best multiplicative scale (1.00 = no systematic bias) ===')
    scales = {}
    for target in ('CLV_fuel', 'CLV_nonfuel'):
        def stats(f):
            y, p = f['val'][target].to_numpy(), f['preds'][target]
            s = best_scale(y, p)
            return s, float(np.mean(y - p)), T.rmse(y, p), T.rmse(y, s * p)
        s_h, r_h, e_h, e_hs = stats(hol)
        s_r = float(np.mean([stats(f)[0] for f in reg]))
        ratio = s_h / s_r
        scales[target] = round(ratio, 3)
        print(f'{target}: holiday scale {s_h:.3f} (mean residual {r_h:+.4f}, RMSE {e_h:.4f} -> {e_hs:.4f} if rescaled); '
              f'ordinary scale {s_r:.3f}; seasonal ratio {ratio:.3f}')
    print('A ratio below 1 means Dec-Feb comes in lower than the model expects. Apply the ratio, not the raw scale.')

    out = T.CACHE / f'holiday_check_{args.version}.json'
    out.write_text(json.dumps({
        'regular_folds': args.regular,
        'bias_delta': {name: round(float(delta[g[0]]), 1) for name, g in zip(group_names, groups)},
        'suggested_bias': {labels[i]: float(suggested[i]) for i in range(k)},
        'scale_ratio': scales,
    }, indent=2))
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()