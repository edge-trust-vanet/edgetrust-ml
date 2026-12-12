"""Leakage audit for the EdgeTrust-VANET dataset.

Checks
  1. No forbidden column (absolute position, trust scores, post-hoc counters,
     attack metadata) is a classifier input.
  2. The feature extractor never reads the label (source inspection).
  3. No single feature is (close to) a function of the label: single-feature
     ROC-AUC must stay below 0.99.
  4. Train/validation/test are disjoint by vehicle trajectory and by row hash.
  5. A model trained on shuffled labels scores at chance on the test split.
  6. Random-row versus group-by-trajectory split, to show the optimism of
     row-level splitting.
  7. Legacy inputs that were removed (vanet_malicious_nodes.csv) are re-audited
     so the reason for removal is recorded.

Output: results/leakage_audit_report.json, results/leakage_audit.png
"""

import hashlib
import inspect
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_veremi  # noqa: E402
from features import FEATURES, FORBIDDEN, GROUP_COLUMN, LABEL  # noqa: E402
from splits import group_split  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE_DIR, 'data', 'edgetrust_dataset.csv.gz')
LEGACY = os.path.join(BASE_DIR, 'archive', 'legacy', 'data', 'vanet_malicious_nodes.csv')
RESULTS = os.path.join(BASE_DIR, 'results')
SEED = 42
AUC_LIMIT = 0.99


def auc_sym(y, x):
    a = roc_auc_score(y, x)
    return float(max(a, 1.0 - a))


def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1,
                                  class_weight='balanced', random_state=seed)


def score(model, X, y):
    p = model.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {'accuracy': round(accuracy_score(y, yhat) * 100, 2),
            'f1_malicious': round(f1_score(y, yhat) * 100, 2),
            'roc_auc': round(roc_auc_score(y, p) * 100, 2)}


def row_hash(df):
    cols = ['simulation_id', 'node_id', 'message_id']
    return df[cols].astype(str).agg('|'.join, axis=1).map(lambda s: hashlib.sha256(s.encode()).hexdigest())


def main():
    df = pd.read_csv(DATA)
    report = {'dataset': os.path.relpath(DATA, BASE_DIR), 'rows': int(len(df)), 'features': FEATURES}

    forbidden_used = sorted(set(FEATURES) & set(FORBIDDEN))
    report['check_1_forbidden_features_used'] = forbidden_used

    src = inspect.getsource(extract_veremi.stream_features)
    label_refs = [w for w in ('attackerType', 'is_malicious', 'gt[', 'label') if w in src]
    report['check_2_extractor_reads_label'] = label_refs

    single = {c: round(auc_sym(df[LABEL], df[c]), 4) for c in FEATURES}
    report['check_3_single_feature_auc'] = single
    report['check_3_features_over_limit'] = [c for c, a in single.items() if a >= AUC_LIMIT]

    tr, va, te = group_split(df, seed=SEED)
    groups = [set(x[GROUP_COLUMN]) for x in (tr, va, te)]
    hashes = [set(row_hash(x)) for x in (tr, va, te)]
    dup_key = [GROUP_COLUMN, 'rcv_time'] + FEATURES
    report['check_4_duplicate_messages'] = int(df.duplicated(dup_key).sum())
    report['check_4_split'] = {
        'rows': [len(tr), len(va), len(te)],
        'trajectories': [len(g) for g in groups],
        'shared_trajectories': len(groups[0] & groups[1]) + len(groups[0] & groups[2]) + len(groups[1] & groups[2]),
        'shared_row_hashes': len(hashes[0] & hashes[1]) + len(hashes[0] & hashes[2]) + len(hashes[1] & hashes[2]),
    }

    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(tr[LABEL].values)
    m = rf().fit(tr[FEATURES], shuffled)
    report['check_5_shuffled_label_control'] = score(m, te[FEATURES], te[LABEL])

    m_group = rf().fit(tr[FEATURES], tr[LABEL])
    group_scores = score(m_group, te[FEATURES], te[LABEL])
    r_tr, r_te = train_test_split(df, test_size=0.15, random_state=SEED, stratify=df[LABEL])
    m_row = rf().fit(r_tr[FEATURES], r_tr[LABEL])
    row_scores = score(m_row, r_te[FEATURES], r_te[LABEL])
    report['check_6_split_comparison'] = {'random_row_split': row_scores, 'group_trajectory_split': group_scores}

    if os.path.exists(LEGACY):
        leg = pd.read_csv(LEGACY)
        cols = [c for c in leg.columns if c not in ('node_id', 'is_malicious')]
        report['check_7_legacy_vanet_malicious_nodes'] = {
            'rows': int(len(leg)),
            'single_feature_auc': {c: round(auc_sym(leg['is_malicious'], leg[c]), 4) for c in cols},
            'rows_with_drop_ratio_above_1': int((leg['packet_drop_ratio'] > 1).sum()),
            'malicious_trust_score_max': round(float(leg.loc[leg.is_malicious == 1, 'trust_score'].max()), 4),
            'note': 'Trust columns separate the classes (AUC ~0.96, malicious trust_score never above 0.30) while all '
                    'other columns are at chance (AUC ~0.5), i.e. the trust columns encode the label. The first '
                    'position_x value equals numpy seed-42 rand()*1000, so the file was generated with numpy. Removed.',
        }

    ok = (not forbidden_used and not label_refs and not report['check_3_features_over_limit']
          and report['check_4_duplicate_messages'] == 0
          and report['check_4_split']['shared_trajectories'] == 0
          and report['check_4_split']['shared_row_hashes'] == 0
          and report['check_5_shuffled_label_control']['roc_auc'] < 60)
    report['passed'] = bool(ok)
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(report, open(os.path.join(RESULTS, 'leakage_audit_report.json'), 'w'), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = list(single)
    ax[0].barh(names, [single[n] for n in names], color='#334155')
    ax[0].axvline(AUC_LIMIT, color='#b91c1c', ls='--', label='limit 0.99')
    ax[0].set_xlim(0.45, 1.0)
    ax[0].set_xlabel('single-feature ROC-AUC')
    ax[0].legend(loc='lower right')
    labels = ['random row split', 'group split\n(by trajectory)', 'shuffled labels']
    vals = [row_scores['f1_malicious'], group_scores['f1_malicious'], report['check_5_shuffled_label_control']['f1_malicious']]
    ax[1].bar(labels, vals, color=['#94a3b8', '#1d4ed8', '#cbd5e1'])
    ax[1].set_ylabel('test F1, malicious class (%)')
    for i, v in enumerate(vals):
        ax[1].text(i, v + 1, f'{v:.1f}', ha='center')
    ax[1].set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'leakage_audit.png'), dpi=200)
    print(json.dumps(report, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
