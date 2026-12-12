"""Feature-group ablation: Random Forest retrained on feature subsets, 5 seeds, trajectory split.

Reports held-out VeReMi metrics and, when the edgetrust-core simulation logs are present,
the F1 of the same model on all RSU message logs (transfer).
Output: results/feature_ablation.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

from features import FEATURES, LABEL
from splits import group_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'edgetrust_dataset.csv.gz')
SIM = os.path.join(os.path.dirname(ROOT), 'edgetrust-core', 'results', 'raw', 'simulation')
SEEDS = [42, 7, 1234, 2024, 31337]
GEOMETRY = ['claimed_distance', 'displacement_residual', 'heading_motion_diff']
RADIO_TIMING = ['beacon_interval', 'packet_drop_ratio', 'reception_delay_ms', 'signal_strength']
KINEMATIC = ['speed', 'acceleration', 'displacement_residual', 'heading_motion_diff', 'has_previous']
GROUPS = {
    'all 10 features': FEATURES,
    'without claimed_distance': [f for f in FEATURES if f != 'claimed_distance'],
    'without geometry (3)': [f for f in FEATURES if f not in GEOMETRY],
    'geometry only (3)': GEOMETRY,
    'kinematic only (5)': KINEMATIC,
    'radio and timing only (4)': RADIO_TIMING,
}


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {'f1': f1_score(y, pred, zero_division=0) * 100, 'roc_auc': roc_auc_score(y, p) * 100,
            'false_alarm_rate': fp / max(1, fp + tn) * 100}


def main():
    df = pd.read_csv(DATA)
    sim_files = sorted(glob.glob(os.path.join(SIM, '*', '*', 'rsu_messages.csv.gz')))
    sim = pd.concat([pd.read_csv(f) for f in sim_files]) if sim_files else None
    out = {'model': 'RandomForest(n_estimators=200, max_depth=16, min_samples_leaf=2)', 'seeds': SEEDS,
           'sim_runs': len(sim_files), 'groups': {}}
    for name, cols in GROUPS.items():
        per_seed = []
        for seed in SEEDS:
            tr, _, te = group_split(df, seed)
            rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                        n_jobs=-1, random_state=seed).fit(tr[cols].values, tr[LABEL].values)
            r = metrics(te[LABEL].values, rf.predict_proba(te[cols].values)[:, 1])
            if sim is not None:
                ys = (sim['attack_type'] > 0).astype(int).values
                rs = metrics(ys, rf.predict_proba(sim[cols].values)[:, 1])
                r.update({f'sim_{k}': v for k, v in rs.items()})
            per_seed.append(r)
            print(name, seed, {k: round(v, 2) for k, v in r.items()}, flush=True)
        out['groups'][name] = {'features': cols, **{k: {'mean': round(float(np.mean([r[k] for r in per_seed])), 2),
                                                         'std': round(float(np.std([r[k] for r in per_seed], ddof=1)), 2)}
                                                     for k in per_seed[0]}}
    json.dump(out, open(os.path.join(ROOT, 'results', 'feature_ablation.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
