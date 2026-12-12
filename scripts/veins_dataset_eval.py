"""Train on the EdgeTrust-Veins training runs (Dataset_*, repetitions 5..24, 300 s) and test on the
evaluation runs (Eval_*, repetitions 0..4, 120 s) used everywhere else in the paper.

Also: training-set size curve (1, 5, 10, 20 runs per scenario) and per-attack flag rates.
Output: results/veins_dataset_eval.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from features import FEATURES, LABEL
from sim_training import ATTACKS, ROOT, load_sim, models, score

TRAIN = os.path.join(os.path.dirname(ROOT), 'edgetrust-core', 'results', 'raw', 'edgetrust_veins_dataset')


def load_train():
    parts = []
    for f in sorted(glob.glob(os.path.join(TRAIN, '*', '*', 'rsu_messages.csv.gz'))):
        d = pd.read_csv(f)
        d['scenario'] = f.split(os.sep)[-3].replace('Dataset_', 'Eval_')
        d['sim_seed'] = int(f.split(os.sep)[-2].split('_')[-1])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d[LABEL] = (d['attack_type'] > 0).astype(int)
    return d


def main():
    tr, te = load_train(), load_sim()
    assert not set(tr.sim_seed) & set(te.sim_seed)
    rep = {'train_runs': int(tr.groupby(['scenario', 'sim_seed']).ngroups), 'train_messages': len(tr),
           'train_malicious': int(tr[LABEL].sum()), 'test_runs': int(te.groupby(['scenario', 'sim_seed']).ngroups),
           'test_messages': len(te), 'models': {}, 'per_scenario': {}, 'per_attack': {}, 'size_curve': {}}
    for name, m in models().items():
        m.fit(tr[FEATURES].values, tr[LABEL].values)
        p = m.predict_proba(te[FEATURES].values)[:, 1]
        rep['models'][name] = {k: (round(v, 2) if v is not None else None) for k, v in score(te[LABEL].values, p).items()}
        rep['per_scenario'][name] = {s: round(score(g[LABEL].values, p[g.index])['f1'], 2) for s, g in te.groupby('scenario')}
        fl = pd.DataFrame({'a': te.attack_type.map(ATTACKS).values, 'f': p >= 0.5}).groupby('a').f.mean() * 100
        rep['per_attack'][name] = fl.round(2).to_dict()
        print(name, rep['models'][name], rep['per_scenario'][name], flush=True)
    seeds = sorted(tr.sim_seed.unique())
    for n in (1, 5, 10, len(seeds)):
        f1 = []
        for k in range(min(5, len(seeds) // n)):
            sub = tr[tr.sim_seed.isin(seeds[k * n:(k + 1) * n])]
            m = models()['Random_Forest'].fit(sub[FEATURES].values, sub[LABEL].values)
            f1.append(score(te[LABEL].values, m.predict_proba(te[FEATURES].values)[:, 1])['f1'])
        rep['size_curve'][n] = {'runs_per_scenario': n, 'f1_mean': round(float(np.mean(f1)), 2),
                                'f1_std': round(float(np.std(f1, ddof=1)), 2) if len(f1) > 1 else None, 'repeats': len(f1)}
        print('size', n, rep['size_curve'][n], flush=True)
    json.dump(rep, open(os.path.join(ROOT, 'results', 'veins_dataset_eval.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
