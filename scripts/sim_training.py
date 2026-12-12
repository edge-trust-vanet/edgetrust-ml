"""Train on the EdgeTrust-Veins RSU logs (edgetrust-core/results/raw/simulation) and test on held-out runs.

Protocols
  leave_one_scenario_out : train on 3 traffic scenarios, test on the 4th (all 5 seeds each)
  leave_one_seed_out     : train on 4 simulation seeds of every scenario, test on the 5th
  mixed_loso             : as leave_one_scenario_out, with all VeReMi messages added to training
Models: Random Forest, Decision Tree, LightGBM (same hyperparameters as train_unified_pipeline.py).
Output: results/sim_training.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from features import FEATURES, LABEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(os.path.dirname(ROOT), 'edgetrust-core', 'results', 'raw', 'simulation')
ATTACKS = {0: 'Benign', 1: 'ConstPosOffset', 2: 'RandomPosOffset', 3: 'PosMirroring', 4: 'ConstSpeedOffset',
           5: 'RandomSpeedOffset', 6: 'ZeroSpeedReport', 7: 'SuddenStop', 8: 'SuddenConstSpeed',
           9: 'ReversedHeading', 10: 'FeignedBraking', 11: 'AccelMultiplication', 12: 'DoSFlood',
           13: 'SybilPhantom', 14: 'DataReplay', 15: 'TimeDelay', 16: 'Blackhole'}
MODEL_SEED = 42


def models():
    return {
        'Random_Forest': RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                                n_jobs=-1, random_state=MODEL_SEED),
        'Decision_Tree': DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=MODEL_SEED),
        'LightGBM': LGBMClassifier(n_estimators=200, num_leaves=31,
                                   random_state=MODEL_SEED, verbose=-1),
    }


def load_sim():
    parts = []
    for f in sorted(glob.glob(os.path.join(SIM, '*', '*', 'rsu_messages.csv.gz'))):
        d = pd.read_csv(f)
        d['scenario'] = f.split(os.sep)[-3]
        d['sim_seed'] = int(f.split(os.sep)[-2].split('_')[-1])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d[LABEL] = (d['attack_type'] > 0).astype(int)
    return d


def score(y, p):
    pred = (p >= 0.5).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {'precision': precision_score(y, pred, zero_division=0) * 100,
            'recall': recall_score(y, pred, zero_division=0) * 100,
            'f1': f1_score(y, pred, zero_division=0) * 100,
            'roc_auc': roc_auc_score(y, p) * 100 if len(set(y)) > 1 else None,
            'false_alarm_rate': fp / max(1, fp + tn) * 100}


def run(train, test, tag, per_attack):
    out = {'train_messages': len(train), 'test_messages': len(test), 'models': {}}
    for name, m in models().items():
        m.fit(train[FEATURES].values, train[LABEL].values)
        p = m.predict_proba(test[FEATURES].values)[:, 1]
        out['models'][name] = {k: (round(v, 2) if v is not None else None) for k, v in score(test[LABEL].values, p).items()}
        for a, g in pd.DataFrame({'a': test['attack_type'].values, 'f': p >= 0.5}).groupby('a'):
            per_attack.append({'protocol': tag, 'model': name, 'attack': ATTACKS[a], 'messages': len(g), 'flagged': int(g.f.sum())})
        print(tag, name, out['models'][name], flush=True)
    return out


def main():
    sim = load_sim()
    veremi = pd.read_csv(os.path.join(ROOT, 'data', 'edgetrust_dataset.csv.gz'))[FEATURES + [LABEL]]
    rep = {'features': FEATURES, 'messages': len(sim), 'protocols': {}}
    per_attack = []
    for proto in ('leave_one_scenario_out', 'leave_one_seed_out', 'mixed_loso'):
        key = 'sim_seed' if proto == 'leave_one_seed_out' else 'scenario'
        folds = {}
        for held in sorted(sim[key].unique()):
            tr, te = sim[sim[key] != held], sim[sim[key] == held]
            if proto == 'mixed_loso':
                tr = pd.concat([tr[FEATURES + [LABEL]], veremi], ignore_index=True)
            folds[str(held)] = run(tr, te, proto, per_attack)
        summary = {}
        for name in models():
            vals = {k: [f['models'][name][k] for f in folds.values()] for k in ('f1', 'precision', 'recall', 'false_alarm_rate', 'roc_auc')}
            summary[name] = {k: {'mean': round(float(np.mean(v)), 2), 'std': round(float(np.std(v, ddof=1)), 2)} for k, v in vals.items()}
        rep['protocols'][proto] = {'folds': folds, 'summary': summary}
    pa = pd.DataFrame(per_attack)
    rep['flagged_pct_by_attack'] = {
        proto: {m: (g2.groupby('attack').flagged.sum() / g2.groupby('attack').messages.sum() * 100).round(2).to_dict()
                for m, g2 in g.groupby('model')} for proto, g in pa.groupby('protocol')}
    json.dump(rep, open(os.path.join(ROOT, 'results', 'sim_training.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
