"""Compare one higher-capacity Opportunity model on the existing four time folds."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import train as T
from tune_biases import FOLDS, TUNED, tune, weighted_f1


def main():
    config = json.loads((T.DATA / 'label_config.json').read_text())
    labels = config['opportunity_labels']
    k = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    groups = [[index[c]] for c in TUNED] + [[i for i, label in enumerate(labels) if label.startswith('New')]]
    snaps = {c: pd.read_pickle(T.CACHE / f'snap_{c}.pkl') for c in T.TRAIN_CUTOFFS + FOLDS}

    candidate_params = dict(T.CLF_PARAMS, learning_rate=0.02, num_leaves=63,
                            min_child_samples=60, colsample_bytree=0.5, num_class=k)
    baseline_lp, candidate_lp, truths = {}, {}, {}

    for vc in FOLDS:
        train_cs = [c for c in T.TRAIN_CUTOFFS if pd.Timestamp(c) + pd.DateOffset(months=3) <= pd.Timestamp(vc)]
        train = pd.concat([snaps[c] for c in train_cs], ignore_index=True)
        valid = snaps[vc]
        cols = T.model_cols(train)
        X, Xv = train[cols], valid[cols]
        y = train.Opportunity.map(index)
        yv = valid.Opportunity.map(index)

        base = np.zeros((len(valid), k))
        for params in T.CLF_CONFIGS:
            model = lgb.LGBMClassifier(**dict(params, num_class=k))
            model.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(200, verbose=False)])
            base[:, model.classes_] += model.predict_proba(Xv) / len(T.CLF_CONFIGS)

        candidate = lgb.LGBMClassifier(**candidate_params)
        candidate.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(200, verbose=False)])
        candidate_proba = np.zeros_like(base)
        candidate_proba[:, candidate.classes_] = candidate.predict_proba(Xv)

        baseline_lp[vc] = np.log(base + 1e-9)
        candidate_lp[vc] = np.log((2 * base + candidate_proba) / 3 + 1e-9)
        truths[vc] = yv.to_numpy()
        print(f'{vc}: base argmax={weighted_f1(truths[vc], base.argmax(1), k):.4f}; '
              f'with candidate={weighted_f1(truths[vc], ((2 * base + candidate_proba) / 3).argmax(1), k):.4f}; '
              f'candidate_iteration={candidate.best_iteration_}', flush=True)

    print('\nHeld-out bias-tuned weighted F1:')
    base_scores, candidate_scores = [], []
    for vc in FOLDS:
        others = [c for c in FOLDS if c != vc]
        base_bias = tune([baseline_lp[c] for c in others], [truths[c] for c in others], groups, k)
        candidate_bias = tune([candidate_lp[c] for c in others], [truths[c] for c in others], groups, k)
        base_f1 = weighted_f1(truths[vc], (baseline_lp[vc] + base_bias).argmax(1), k)
        candidate_f1 = weighted_f1(truths[vc], (candidate_lp[vc] + candidate_bias).argmax(1), k)
        base_scores.append(base_f1)
        candidate_scores.append(candidate_f1)
        print(f'{vc}: base={base_f1:.4f}; candidate ensemble={candidate_f1:.4f}; delta={candidate_f1-base_f1:+.4f}')
    print(f'mean: base={np.mean(base_scores):.4f}; candidate ensemble={np.mean(candidate_scores):.4f}; '
          f'delta={np.mean(candidate_scores)-np.mean(base_scores):+.4f}')


if __name__ == '__main__':
    main()
