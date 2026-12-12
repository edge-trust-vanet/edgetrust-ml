"""Offline benchmark of the EdgeTrust-VANET classifiers on the VeReMi dataset.

For every seed the data is split by vehicle trajectory (70/15/15), the scaler is
fitted on the training part only, every model is trained on the training part,
and metrics are computed on the held-out test trajectories. The validation part
is reserved for the trust-parameter sweep (scripts/trust_evaluation.py).

Raw outputs : results/raw/offline_benchmark/seed_<s>/{metrics.json,predictions.csv.gz}
Summary     : results/unified_model_metrics.json (mean and std over seeds)
Figures     : results/unified_model_comparison.png, results/unified_feature_importance.png
Models      : models/unified_<name>.pkl (seed 42; not committed)

Usage: python scripts/train_unified_pipeline.py [--seeds 42,7,1234,2024,31337] [--fast]
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURES, GROUP_COLUMN, LABEL  # noqa: E402
from splits import group_split  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE_DIR, 'data', 'edgetrust_dataset.csv.gz')
RESULTS = os.path.join(BASE_DIR, 'results')
RAW = os.path.join(RESULTS, 'raw', 'offline_benchmark')
MODELS = os.path.join(BASE_DIR, 'models')

# Kernel / instance-based models are trained on a stratified subsample of the
# training trajectories' messages to keep training time bounded.
SUBSAMPLE = {'SVM (RBF)': 20000, 'K-Nearest Neighbors': 50000}


def model_suite(seed):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                                n_jobs=-1, random_state=seed),
        'Extra Trees': ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                            n_jobs=-1, random_state=seed),
        'Decision Tree': DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=seed),
        'AdaBoost': AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                                       n_estimators=100, learning_rate=0.5, random_state=seed),
        'Hist Gradient Boosting': HistGradientBoostingClassifier(max_iter=200, random_state=seed),
        'XGBoost': XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=8,
                                 random_state=seed, verbosity=0),
        'LightGBM': LGBMClassifier(n_estimators=200, num_leaves=31, random_state=seed, verbose=-1),
        'CatBoost': CatBoostClassifier(iterations=300, depth=6, random_seed=seed, verbose=0,
                                       thread_count=8),
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=seed),
        'Linear Discriminant Analysis': LinearDiscriminantAnalysis(),
        'Gaussian Naive Bayes': GaussianNB(),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        'MLP Neural Network': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,
                                            early_stopping=True, random_state=seed),
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=seed),
    }


def git_commit():
    try:
        return subprocess.check_output(['git', '-C', BASE_DIR, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def latency_us(model, X, n=2000, reps=3):
    """Median per-message latency of single-row predict_proba calls (Python)."""
    rows = X[:n]
    best = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for i in range(min(200, len(rows))):
            model.predict_proba(rows[i:i + 1])
        best.append((time.perf_counter() - t0) / min(200, len(rows)) * 1e6)
    return round(float(np.median(best)), 2)


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        'accuracy': round(accuracy_score(y, yhat) * 100, 2),
        'precision': round(precision_score(y, yhat, zero_division=0) * 100, 2),
        'recall': round(recall_score(y, yhat) * 100, 2),
        'f1': round(f1_score(y, yhat) * 100, 2),
        'f1_weighted': round(f1_score(y, yhat, average='weighted') * 100, 2),
        'roc_auc': round(roc_auc_score(y, p) * 100, 2),
        'pr_auc': round(average_precision_score(y, p) * 100, 2),
        'false_alarm_rate': round(fp / max(1, fp + tn) * 100, 2),
        'missed_attack_rate': round(fn / max(1, fn + tp) * 100, 2),
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def run_seed(df, seed, save_models):
    tr, va, te = group_split(df, seed=seed)
    scaler = StandardScaler().fit(tr[FEATURES].values)
    Xtr, Xva, Xte = (scaler.transform(x[FEATURES].values) for x in (tr, va, te))
    ytr, yte = tr[LABEL].values, te[LABEL].values
    out_dir = os.path.join(RAW, f'seed_{seed}')
    os.makedirs(out_dir, exist_ok=True)
    preds = te[['simulation_id', 'node_id', GROUP_COLUMN, 'rcv_time', 'attack_name', LABEL]].copy()
    val_preds = va[['simulation_id', 'node_id', GROUP_COLUMN, 'rcv_time', 'attack_name', LABEL]].copy()
    res = {}
    for name, model in model_suite(seed).items():
        X_fit, y_fit = Xtr, ytr
        if name in SUBSAMPLE and len(Xtr) > SUBSAMPLE[name]:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(Xtr), SUBSAMPLE[name], replace=False)
            X_fit, y_fit = Xtr[idx], ytr[idx]
        t0 = time.time()
        model.fit(X_fit, y_fit)
        train_s = time.time() - t0
        p = model.predict_proba(Xte)[:, 1]
        m = metrics(yte, p)
        m['train_time_s'] = round(train_s, 2)
        m['train_rows'] = int(len(X_fit))
        m['python_latency_us'] = latency_us(model, Xte)
        res[name] = m
        col = name.replace(' ', '_').replace('(', '').replace(')', '')
        preds[col] = np.round(p, 5)
        val_preds[col] = np.round(model.predict_proba(Xva)[:, 1], 5)
        if save_models:
            os.makedirs(MODELS, exist_ok=True)
            path = os.path.join(MODELS, f'unified_{col}.pkl')
            joblib.dump(model, path)
            res[name]['pickle_size_kb'] = round(os.path.getsize(path) / 1024, 1)
            if name == 'Random Forest':
                pi = permutation_importance(model, Xte[:20000], yte[:20000], n_repeats=5,
                                            random_state=seed, n_jobs=-1, scoring='f1')
                res['_feature_importance'] = {
                    'gini': dict(zip(FEATURES, np.round(model.feature_importances_ * 100, 3).tolist())),
                    'permutation_f1_drop': dict(zip(FEATURES, np.round(pi.importances_mean * 100, 3).tolist())),
                }
        print(f'  seed {seed} | {name:28s} acc={m["accuracy"]:6.2f} f1={m["f1"]:6.2f} '
              f'FAR={m["false_alarm_rate"]:5.2f} MAR={m["missed_attack_rate"]:5.2f} ({train_s:.1f}s)', flush=True)
    if save_models:
        joblib.dump(scaler, os.path.join(MODELS, 'unified_scaler.pkl'))
    split_info = {'train_rows': len(tr), 'val_rows': len(va), 'test_rows': len(te),
                  'train_trajectories': int(tr[GROUP_COLUMN].nunique()),
                  'val_trajectories': int(va[GROUP_COLUMN].nunique()),
                  'test_trajectories': int(te[GROUP_COLUMN].nunique()),
                  'test_malicious_rows': int(yte.sum())}
    json.dump({'seed': seed, 'split': split_info, 'models': res}, open(os.path.join(out_dir, 'metrics.json'), 'w'), indent=2)
    preds.to_csv(os.path.join(out_dir, 'predictions.csv.gz'), index=False, compression={'method': 'gzip', 'mtime': 0})
    val_preds.to_csv(os.path.join(out_dir, 'val_predictions.csv.gz'), index=False, compression={'method': 'gzip', 'mtime': 0})
    return res, split_info


def cross_density(df, seed=42):
    """Train on low+medium traffic slices, test on the unseen high-density slice."""
    tr = df[df.traffic_density.isin(['low', 'medium'])]
    te = df[df.traffic_density == 'high']
    scaler = StandardScaler().fit(tr[FEATURES].values)
    out = {}
    suite = model_suite(seed)
    for name in ['Random Forest', 'LightGBM', 'AdaBoost', 'Logistic Regression', 'Decision Tree']:
        m = suite[name].fit(scaler.transform(tr[FEATURES].values), tr[LABEL].values)
        out[name] = metrics(te[LABEL].values, m.predict_proba(scaler.transform(te[FEATURES].values))[:, 1])
    return {'train': 'low+medium density', 'test': 'high density', 'train_rows': len(tr),
            'test_rows': len(te), 'models': out}


def summarize(per_seed):
    names = [n for n in per_seed[0] if not n.startswith('_')]
    keys = ['accuracy', 'precision', 'recall', 'f1', 'f1_weighted', 'roc_auc', 'pr_auc',
            'false_alarm_rate', 'missed_attack_rate', 'python_latency_us']
    summary = {}
    for n in names:
        summary[n] = {}
        for k in keys:
            v = np.array([r[n][k] for r in per_seed], dtype=float)
            summary[n][k] = {'mean': round(float(v.mean()), 2), 'std': round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2)}
    return summary


def figures(summary, importance):
    names = sorted(summary, key=lambda n: -summary[n]['f1']['mean'])
    f1 = [summary[n]['f1']['mean'] for n in names]
    err = [summary[n]['f1']['std'] for n in names]
    far = [summary[n]['false_alarm_rate']['mean'] for n in names]
    mar = [summary[n]['missed_attack_rate']['mean'] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(names))
    ax[0].bar(x, f1, yerr=err, color='#1d4ed8', capsize=3)
    ax[0].set_ylabel('F1, malicious class (%)')
    ax[0].set_ylim(0, 100)
    ax[1].bar(x - 0.2, far, 0.4, label='false alarm rate', color='#f59e0b')
    ax[1].bar(x + 0.2, mar, 0.4, label='missed attack rate', color='#b91c1c')
    ax[1].set_ylabel('%')
    ax[1].legend()
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'unified_model_comparison.png'), dpi=200)
    plt.close(fig)
    if importance:
        perm = importance['permutation_f1_drop']
        order = sorted(perm, key=lambda k: perm[k])
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.barh(order, [perm[k] for k in order], color='#334155')
        ax.set_xlabel('drop in test F1 when the feature is permuted (percentage points)')
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, 'unified_feature_importance.png'), dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,7,1234,2024,31337')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    df = pd.read_csv(DATA)
    manifest = json.load(open(os.path.join(BASE_DIR, 'data', 'dataset_manifest.json')))
    per_seed, splits, importance = [], {}, None
    for s in seeds:
        res, split_info = run_seed(df, s, save_models=(s == seeds[0]))
        importance = importance or res.pop('_feature_importance', None)
        res.pop('_feature_importance', None)
        per_seed.append(res)
        splits[s] = split_info
    report = {
        'dataset': manifest['file'], 'dataset_sha256': manifest['sha256'],
        'code_commit': git_commit(), 'features': FEATURES, 'seeds': seeds, 'splits': splits,
        'machine': {'cpu': cpu_name(), 'python': platform.python_version(),
                    'sklearn': __import__('sklearn').__version__},
        'latency_note': 'python_latency_us = median time of one single-row predict_proba call in Python; '
                        'it is not the latency of compiled C++ code.',
        'subsampled_models': SUBSAMPLE,
        'models': summarize(per_seed),
        'feature_importance_seed_%d' % seeds[0]: importance,
        'cross_density': cross_density(df, seeds[0]),
    }
    json.dump(report, open(os.path.join(RESULTS, 'unified_model_metrics.json'), 'w'), indent=2)
    figures(report['models'], importance)
    print('saved results/unified_model_metrics.json')


if __name__ == '__main__':
    main()
