"""Write a submission variant from saved test predictions, in seconds, without refitting.

Needs cache/test_preds_<version>.pkl (written by `python train.py`). With no options it reproduces
submissions/submission_<version>.csv exactly, which is checked.

Final submission (the two private-leaderboard picks):
  python make_variants.py --pick 1    # -> var_v5_i-05-g02.csv:  Stable -0.1, Inactivity -0.5, Growth: Fuel +0.2
  python make_variants.py --pick 2    # -> var_v5_gfuel-p02.csv: Stable -0.1, Growth: Fuel +0.2

Examples:
  python make_variants.py --name base                             # sanity check: identical to v5
  python make_variants.py --name inact0   --bias Inactivity=0
  python make_variants.py --name gfuel-03 --bias "Growth: Fuel=-0.3"
  python make_variants.py --name adopt07  --bias Adoption=0.7
  python make_variants.py --name hol      --holiday                # biases suggested by holiday_check.py
  python make_variants.py --name nf097    --nonfuel-scale 0.97
  python make_variants.py --name holscale --holiday-scale          # scale ratios from holiday_check.py

--bias keys: an exact label, a unique part of one ("Growth: Fuel", "Inactivity"), or "Adoption"
for the shared New-category bias. Later --bias options override earlier ones and --holiday.
Every variant is logged to submissions/variants_log.csv; fill in public_score after submitting.
"""
import argparse
import csv
import json
from datetime import datetime

import numpy as np
import pandas as pd

import train as T

# Test-quarter biases of the two private-leaderboard picks. Stable -0.1 is backed by the holiday fold in
# holiday_check.py; Growth: Fuel +0.2 and Inactivity -0.5 were chosen on the public leaderboard (README).
PICKS = {'1': ('i-05-g02', ['Stable=-0.1', 'Inactivity=-0.5', 'Growth: Fuel=0.2']),
         '2': ('gfuel-p02', ['Stable=-0.1', 'Growth: Fuel=0.2'])}


def resolve(key, labels):
    if key.lower() == 'adoption':
        return [l for l in labels if l.startswith('New')]
    if key in labels:
        return [key]
    hits = [l for l in labels if key.lower() in l.lower()]
    if len(hits) != 1:
        raise SystemExit(f'--bias key "{key}" matches {len(hits)} labels: {hits}')
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name')
    ap.add_argument('--pick', choices=sorted(PICKS), help='write a final private-leaderboard pick')
    ap.add_argument('--version', default='v5')
    ap.add_argument('--bias', action='append', default=[], metavar='LABEL=VALUE')
    ap.add_argument('--holiday', action='store_true', help='start from holiday_check suggested biases')
    ap.add_argument('--fuel-scale', type=float, default=1.0)
    ap.add_argument('--nonfuel-scale', type=float, default=1.0)
    ap.add_argument('--holiday-scale', action='store_true', help='multiply by holiday_check scale ratios')
    args = ap.parse_args()
    if args.pick:
        args.name, pick_bias = PICKS[args.pick]
        args.bias = pick_bias + args.bias
    elif not args.name:
        ap.error('--name or --pick is required')

    saved = pd.read_pickle(T.CACHE / f'test_preds_{args.version}.pkl')
    labels = saved['labels']
    base_bias = {l: T.CLASS_BIAS.get(l, T.ADOPTION_BIAS if l.startswith('New') else 0.0) for l in labels}
    bias = dict(base_bias)

    hol = None
    if args.holiday or args.holiday_scale:
        hol = json.loads((T.CACHE / f'holiday_check_{args.version}.json').read_text())
    if args.holiday:
        bias.update(hol['suggested_bias'])
    for item in args.bias:
        key, _, value = item.rpartition('=')
        for l in resolve(key.strip(), labels):
            bias[l] = float(value)

    fuel_scale, nonfuel_scale = args.fuel_scale, args.nonfuel_scale
    if args.holiday_scale:
        fuel_scale *= hol['scale_ratio']['CLV_fuel']
        nonfuel_scale *= hol['scale_ratio']['CLV_nonfuel']

    lp = np.log(saved['proba'] + 1e-9)
    b = np.array([bias[l] for l in labels])
    b0 = np.array([base_bias[l] for l in labels])
    opp = np.array(labels)[(lp + b).argmax(1)]
    opp0 = np.array(labels)[(lp + b0).argmax(1)]

    sub = pd.DataFrame({'ID': saved['ID'], 'CLV_fuel': saved['CLV_fuel'] * fuel_scale,
                        'CLV_nonfuel': saved['CLV_nonfuel'] * nonfuel_scale, 'Opportunity': opp})
    ids = pd.read_csv(T.DATA / 'test.csv', dtype=str).ID
    sub = sub.set_index('ID').loc[ids].reset_index()

    unchanged = not args.bias and not args.holiday and fuel_scale == 1 and nonfuel_scale == 1
    ref = T.ROOT / 'submissions' / f'submission_{args.version}.csv'
    if unchanged and ref.exists():
        r = pd.read_csv(ref, dtype={'ID': str})
        same = (r.Opportunity.equals(sub.Opportunity)
                and np.allclose(r.CLV_fuel, sub.CLV_fuel) and np.allclose(r.CLV_nonfuel, sub.CLV_nonfuel))
        print('Sanity check vs', ref.name, ':', 'IDENTICAL' if same else 'DIFFERENT - check before submitting')

    out = T.ROOT / 'submissions' / f'var_{args.version}_{args.name}.csv'
    out.parent.mkdir(exist_ok=True)
    sub.to_csv(out, index=False)

    changed = {l: bias[l] for l in labels if bias[l] != base_bias[l]}
    n_flip = int((opp != opp0).sum())
    log = T.ROOT / 'submissions' / 'variants_log.csv'
    new = not log.exists()
    with log.open('a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['time', 'file', 'bias_changes', 'fuel_scale', 'nonfuel_scale', 'labels_changed', 'public_score'])
        w.writerow([datetime.now().isoformat(timespec='seconds'), out.name, json.dumps(changed),
                    round(fuel_scale, 4), round(nonfuel_scale, 4), n_flip, ''])

    print(f'Wrote {out}')
    print(f'Bias changes vs train.py: {changed or "none"}   scales: fuel x{fuel_scale:.3f}, nonfuel x{nonfuel_scale:.3f}')
    print(f'Opportunity labels changed vs base: {n_flip} of {len(opp)} ({100 * n_flip / len(opp):.1f}%)')
    mix = pd.DataFrame({'base%': pd.Series(opp0).value_counts(normalize=True),
                        'variant%': pd.Series(opp).value_counts(normalize=True)}).fillna(0) * 100
    print(mix.sort_values('variant%', ascending=False).round(1).to_string())


if __name__ == '__main__':
    main()