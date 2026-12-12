"""Cross-dataset matrix: Random Forest trained on one simulator dataset, tested on each.

Datasets: VeReMi v1 (corrected), VeReMi Extension (MixAll), EdgeTrust-Veins (20 evaluation runs).
Features: the 9 features available in all three (signal_strength is absent in VeReMi Extension).
Diagonal: held-out groups of the same dataset (VeReMi: trajectory split per seed; Veins:
leave-one-scenario-out). Off-diagonal: trained on the training split of the source (seeded),
tested on the whole target dataset. 5 seeds.
Output: results/cross_dataset.json
"""
import json
import os

import numpy as np
import pandas as pd

from features import FEATURES, LABEL
from sim_training import load_sim, models, score
from splits import group_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATS = [f for f in FEATURES if f != 'signal_strength']
SEEDS = [42, 7, 1234, 2024, 31337]


def rf(seed):
    return models()['Random_Forest'].set_params(random_state=seed)


def main():
    data = {'VeReMi v1': pd.read_csv(os.path.join(ROOT, 'data', 'edgetrust_dataset.csv.gz')),
            'VeReMi Extension': pd.read_csv(os.path.join(ROOT, 'data', 'veremi_extension_mixall.csv.gz')),
            'EdgeTrust-Veins': load_sim()}
    res = {s: {t: [] for t in data} for s in data}
    for seed in SEEDS:
        for src, d in data.items():
            if src == 'EdgeTrust-Veins':
                for held in sorted(d.scenario.unique()):
                    tr, te = d[d.scenario != held], d[d.scenario == held]
                    m = rf(seed).fit(tr[FEATS].values, tr[LABEL].values)
                    res[src][src].append(score(te[LABEL].values, m.predict_proba(te[FEATS].values)[:, 1]))
                tr = d
            else:
                tr, _, te = group_split(d, seed)
                m = rf(seed).fit(tr[FEATS].values, tr[LABEL].values)
                res[src][src].append(score(te[LABEL].values, m.predict_proba(te[FEATS].values)[:, 1]))
            m = rf(seed).fit(tr[FEATS].values, tr[LABEL].values)
            for tgt, dt in data.items():
                if tgt != src:
                    res[src][tgt].append(score(dt[LABEL].values, m.predict_proba(dt[FEATS].values)[:, 1]))
        print('seed', seed, {s: {t: round(v[-1]['f1'], 1) for t, v in r.items()} for s, r in res.items()}, flush=True)
    out = {'features': FEATS, 'model': 'Random_Forest', 'seeds': SEEDS, 'matrix': {
        s: {t: {k: {'mean': round(float(np.mean([x[k] for x in v])), 2), 'std': round(float(np.std([x[k] for x in v], ddof=1)), 2)}
                for k in ('f1', 'recall', 'false_alarm_rate', 'roc_auc')} for t, v in r.items()} for s, r in res.items()}}
    json.dump(out, open(os.path.join(ROOT, 'results', 'cross_dataset.json'), 'w'), indent=1)
    for s, r in out['matrix'].items():
        print(s, {t: (v['f1']['mean'], v['false_alarm_rate']['mean']) for t, v in r.items()})


if __name__ == '__main__':
    main()
