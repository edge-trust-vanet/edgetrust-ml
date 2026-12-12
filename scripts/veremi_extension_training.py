"""Benchmark on VeReMi Extension (MixAll) and cross-dataset transfer to/from EdgeTrust-Veins.

Features: the 10 corrected features without signal_strength (VeReMi Extension logs no RSSI).
Split: sender vehicles (trajectory_id) disjoint between train/val/test, 5 seeds.
Output: results/veremi_extension.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import FEATURES, LABEL
from sim_training import load_sim, models, score
from splits import group_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'veremi_extension_mixall.csv.gz')
FEATS = [f for f in FEATURES if f != 'signal_strength']
SEEDS = [42, 7, 1234, 2024, 31337]


def agg(rows):
    return {k: {'mean': round(float(np.mean([r[k] for r in rows])), 2),
                'std': round(float(np.std([r[k] for r in rows], ddof=1)), 2)} for k in rows[0]}


def main():
    ext = pd.read_csv(DATA)
    sim = load_sim()
    rep = {'features': FEATS, 'messages': len(ext), 'malicious': int(ext[LABEL].sum()),
           'senders': int(ext.trajectory_id.nunique()),
           'single_feature_auc': {f: round(float(max(roc_auc_score(ext[LABEL], ext[f]), 1 - roc_auc_score(ext[LABEL], ext[f]))) * 100, 2) for f in FEATS}}
    within, to_sim, shuffled, per_attack = {}, {}, [], []
    for seed in SEEDS:
        tr, _, te = group_split(ext, seed)
        assert not set(tr.trajectory_id) & set(te.trajectory_id)
        for name, m in models().items():
            m.set_params(random_state=seed)
            m.fit(tr[FEATS].values, tr[LABEL].values)
            p = m.predict_proba(te[FEATS].values)[:, 1]
            within.setdefault(name, []).append(score(te[LABEL].values, p))
            to_sim.setdefault(name, []).append(score(sim[LABEL].values, m.predict_proba(sim[FEATS].values)[:, 1]))
            if name == 'Random_Forest':
                for a, g in pd.DataFrame({'a': te.attack_name.values, 'f': p >= 0.5}).groupby('a'):
                    per_attack.append({'seed': seed, 'attack': a, 'messages': len(g), 'flagged': int(g.f.sum())})
        rf = models()['Random_Forest'].set_params(random_state=seed)
        rf.fit(tr[FEATS].values, np.random.default_rng(seed).permutation(tr[LABEL].values))
        shuffled.append(score(te[LABEL].values, rf.predict_proba(te[FEATS].values)[:, 1]))
        print(seed, {n: round(v[-1]['f1'], 2) for n, v in within.items()}, 'to_sim', {n: round(v[-1]['f1'], 2) for n, v in to_sim.items()}, flush=True)
    rep['within_extension'] = {n: agg(v) for n, v in within.items()}
    rep['extension_to_veins'] = {n: agg(v) for n, v in to_sim.items()}
    rep['shuffled_label_control'] = agg(shuffled)
    pa = pd.DataFrame(per_attack).groupby('attack')[['messages', 'flagged']].sum()
    rep['random_forest_flagged_pct_by_attack'] = (pa.flagged / pa.messages * 100).round(2).to_dict()
    # Veins -> Extension: train on all EdgeTrust-Veins runs
    rep['veins_to_extension'] = {}
    for name, m in models().items():
        m.fit(sim[FEATS].values, sim[LABEL].values)
        rep['veins_to_extension'][name] = {k: (round(v, 2) if v is not None else None)
                                           for k, v in score(ext[LABEL].values, m.predict_proba(ext[FEATS].values)[:, 1]).items()}
    print(json.dumps({k: rep[k] for k in ('within_extension', 'extension_to_veins', 'veins_to_extension', 'shuffled_label_control', 'random_forest_flagged_pct_by_attack', 'single_feature_auc')}, indent=0)[:6000])
    json.dump(rep, open(os.path.join(ROOT, 'results', 'veremi_extension.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
