"""Leakage controls for the EdgeTrust-Veins RSU logs.

1. single-feature ROC-AUC over all messages;
2. shuffled-label control: Random Forest trained on permuted labels, leave-one-scenario-out;
3. checks that no identifier or label column is among the model features.
Output: results/sim_leakage_check.json
"""
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

from features import FEATURES, LABEL
from sim_training import ROOT, load_sim


def main():
    sim = load_sim()
    y = sim[LABEL].values
    rep = {'messages': len(sim),
           'identifier_or_label_in_features': sorted(set(FEATURES) & {'rsu_id', 'sender_id', 'sequence_number', 'rcv_time', 'attack_type', LABEL}),
           'single_feature_auc': {f: round(float(max(roc_auc_score(y, sim[f]), 1 - roc_auc_score(y, sim[f]))) * 100, 2) for f in FEATURES},
           'shuffled_label_loso': {}}
    rng = np.random.default_rng(42)
    for held in sorted(sim.scenario.unique()):
        tr, te = sim[sim.scenario != held], sim[sim.scenario == held]
        rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, n_jobs=-1, random_state=42)
        rf.fit(tr[FEATURES].values, rng.permutation(tr[LABEL].values))
        p = rf.predict_proba(te[FEATURES].values)[:, 1]
        rep['shuffled_label_loso'][held] = {'f1': round(f1_score(te[LABEL], p >= 0.5, zero_division=0) * 100, 2),
                                           'roc_auc': round(roc_auc_score(te[LABEL], p) * 100, 2)}
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(ROOT, 'results', 'sim_leakage_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
