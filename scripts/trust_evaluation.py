"""Measured effect of the EMA trust layer on held-out VeReMi sender streams.

Uses the per-message classifier probabilities written by
train_unified_pipeline.py (validation and test trajectories, every seed).
For each sender stream, in reception order:

    E_t = 1 - P(malicious | x_t)
    T_t = alpha * T_{t-1} + (1 - alpha) * E_t,   T_0 = 0.5
    message flagged if T_t < T_block              (classifier + trust)
    message flagged if P(malicious | x_t) >= 0.5   (classifier only)

alpha and T_block are swept on the validation trajectories; the selected values
and the paper defaults (alpha = 0.7, T_block = 0.4) are then scored on the test
trajectories. Nothing in this script is fitted on test data.

Raw outputs : results/raw/trust_evaluation/seed_<s>/{val_sweep.csv,test_sweep.csv}
Summary     : results/trust_evaluation.json
Figures     : results/trust_alpha_sensitivity.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_IN = os.path.join(BASE_DIR, 'results', 'raw', 'offline_benchmark')
RAW_OUT = os.path.join(BASE_DIR, 'results', 'raw', 'trust_evaluation')
RESULTS = os.path.join(BASE_DIR, 'results')
MODELS = ['AdaBoost', 'Logistic_Regression', 'Random_Forest', 'LightGBM', 'Decision_Tree']
ALPHAS = [round(a, 2) for a in np.arange(0.1, 0.95, 0.1)]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
T0 = 0.5
DEFAULT = (0.7, 0.4)
DEPLOYED = os.environ.get('EDGETRUST_DEPLOYED_MODEL', 'Random_Forest')


def ema_trust(df, col, alpha):
    """Trust after each message, per sender stream (df sorted by node_id, rcv_time)."""
    e = 1.0 - df[col].values
    first = np.r_[True, df['node_id'].values[1:] != df['node_id'].values[:-1]]
    t = np.empty(len(e))
    prev = T0
    for i in range(len(e)):
        if first[i]:
            prev = T0
        prev = alpha * prev + (1.0 - alpha) * e[i]
        t[i] = prev
    return t


def score(df, flagged):
    y = df['is_malicious'].values
    tp = int(((flagged == 1) & (y == 1)).sum())
    fp = int(((flagged == 1) & (y == 0)).sum())
    fn = int(((flagged == 0) & (y == 1)).sum())
    tn = int(((flagged == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    tmp = df[['node_id', 'is_malicious']].copy()
    tmp['flag'] = flagged
    tmp['idx'] = tmp.groupby('node_id').cumcount()
    streams = tmp.groupby('node_id').agg(mal=('is_malicious', 'max'), any_flag=('flag', 'max'))
    benign = streams[streams.mal == 0]
    mal_ids = streams[streams.mal == 1].index
    first_flag = tmp[(tmp.flag == 1) & tmp.node_id.isin(mal_ids)].groupby('node_id').idx.min()
    return {
        'accuracy': round((tp + tn) / len(y) * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1': round(2 * prec * rec / max(1e-12, prec + rec) * 100, 2),
        'false_alarm_rate': round(fp / max(1, fp + tn) * 100, 2),
        'missed_attack_rate': round(fn / max(1, fn + tp) * 100, 2),
        'false_isolation_rate': round(float(benign.any_flag.mean()) * 100, 2),
        'attacker_streams_detected': round(len(first_flag) / max(1, len(mal_ids)) * 100, 2),
        'mean_detection_delay_msgs': round(float(first_flag.mean()) + 1, 2) if len(first_flag) else None,
    }


def sweep(df, col):
    rows = [{'alpha': None, 'threshold': None, 'mode': 'classifier_only',
             **score(df, (df[col].values >= 0.5).astype(int))}]
    for a in ALPHAS:
        t = ema_trust(df, col, a)
        for th in THRESHOLDS:
            rows.append({'alpha': a, 'threshold': th, 'mode': 'classifier_plus_trust',
                         **score(df, (t < th).astype(int))})
    return pd.DataFrame(rows)


def main():
    seeds = sorted(int(d.split('_')[1]) for d in os.listdir(RAW_IN) if d.startswith('seed_'))
    if not seeds:
        sys.exit('run train_unified_pipeline.py first')
    per_seed = {}
    for s in seeds:
        val = pd.read_csv(os.path.join(RAW_IN, f'seed_{s}', 'val_predictions.csv.gz')).sort_values(['node_id', 'rcv_time'])
        test = pd.read_csv(os.path.join(RAW_IN, f'seed_{s}', 'predictions.csv.gz')).sort_values(['node_id', 'rcv_time'])
        out = os.path.join(RAW_OUT, f'seed_{s}')
        os.makedirs(out, exist_ok=True)
        per_seed[s] = {}
        for m in MODELS:
            vs, ts = sweep(val, m), sweep(test, m)
            vs.insert(0, 'model', m)
            ts.insert(0, 'model', m)
            vs.to_csv(os.path.join(out, f'val_sweep_{m}.csv'), index=False)
            ts.to_csv(os.path.join(out, f'test_sweep_{m}.csv'), index=False)
            trust_rows = vs[vs['mode'] == 'classifier_plus_trust']
            best = trust_rows.sort_values('f1', ascending=False).iloc[0]
            pick = lambda a, th: ts[(ts.alpha == a) & (ts.threshold == th)].iloc[0].to_dict()
            per_seed[s][m] = {
                'classifier_only': ts[ts['mode'] == 'classifier_only'].iloc[0].to_dict(),
                'trust_default': pick(*DEFAULT),
                'trust_val_selected': pick(best.alpha, best.threshold),
            }
            print(f'seed {s} {m:20s} clf F1={per_seed[s][m]["classifier_only"]["f1"]:.2f} '
                  f'trust(0.7,0.4) F1={per_seed[s][m]["trust_default"]["f1"]:.2f} '
                  f'trust(val {best.alpha},{best.threshold}) F1={per_seed[s][m]["trust_val_selected"]["f1"]:.2f}', flush=True)

    keys = ['accuracy', 'precision', 'recall', 'f1', 'false_alarm_rate', 'missed_attack_rate',
            'false_isolation_rate', 'attacker_streams_detected', 'mean_detection_delay_msgs']
    summary = {}
    for m in MODELS:
        summary[m] = {}
        for mode in ['classifier_only', 'trust_default', 'trust_val_selected']:
            summary[m][mode] = {}
            for k in keys:
                v = np.array([per_seed[s][m][mode][k] for s in seeds if per_seed[s][m][mode][k] is not None], float)
                summary[m][mode][k] = {'mean': round(float(v.mean()), 2), 'std': round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0}
            if mode == 'trust_val_selected':
                summary[m][mode]['selected'] = [[per_seed[s][m][mode]['alpha'], per_seed[s][m][mode]['threshold']] for s in seeds]

    # alpha / threshold tables on test, averaged over seeds (for the paper figure/table)
    def mean_test(m, filt):
        frames = [pd.read_csv(os.path.join(RAW_OUT, f'seed_{s}', f'test_sweep_{m}.csv')) for s in seeds]
        allf = pd.concat(frames)
        allf = allf[filt(allf)]
        return allf.groupby(['alpha', 'threshold'])[keys].agg(['mean', 'std']).round(2)

    # One operating point for deployment: maximise mean validation F1 over seeds.
    ref = DEPLOYED
    val_all = pd.concat([pd.read_csv(os.path.join(RAW_OUT, f'seed_{s}', f'val_sweep_{ref}.csv')) for s in seeds])
    val_mean = val_all[val_all['mode'] == 'classifier_plus_trust'].groupby(['alpha', 'threshold'])['f1'].mean()
    sel_alpha, sel_thr = val_mean.idxmax()
    test_all = pd.concat([pd.read_csv(os.path.join(RAW_OUT, f'seed_{s}', f'test_sweep_{ref}.csv')) for s in seeds])
    sel_test = test_all[(test_all.alpha == sel_alpha) & (test_all.threshold == sel_thr)][keys].agg(['mean', 'std']).round(2)
    clf_test = test_all[test_all['mode'] == 'classifier_only'][keys].agg(['mean', 'std']).round(2)
    alpha_tab = mean_test(ref, lambda d: d.threshold == DEFAULT[1])
    thr_tab = mean_test(ref, lambda d: d.alpha == DEFAULT[0])
    report = {
        'seeds': seeds, 'T0': T0, 'default_alpha_threshold': DEFAULT,
        'selection': 'alpha and T_block chosen per seed by maximum F1 on validation trajectories',
        'models': summary,
        'selected': {'model': ref, 'alpha': float(sel_alpha), 'T_block': float(sel_thr),
                     'rule': 'maximum mean validation F1 over seeds',
                     'test': {k: {'mean': sel_test.loc['mean', k], 'std': sel_test.loc['std', k]} for k in keys},
                     'test_classifier_only': {k: {'mean': clf_test.loc['mean', k], 'std': clf_test.loc['std', k]} for k in keys}},
        f'{ref}_alpha_sweep_at_T0.4_test': {str(a): {k: alpha_tab.loc[(a, DEFAULT[1]), (k, 'mean')] for k in keys} for a, _ in alpha_tab.index},
        f'{ref}_threshold_sweep_at_alpha0.7_test': {str(t): {k: thr_tab.loc[(DEFAULT[0], t), (k, 'mean')] for k in keys} for _, t in thr_tab.index},
    }
    json.dump(report, open(os.path.join(RESULTS, 'trust_evaluation.json'), 'w'), indent=2, default=float)

    a = [x for x, _ in alpha_tab.index]
    fig, ax1 = plt.subplots(figsize=(6.4, 4))
    ax1.errorbar(a, alpha_tab[('false_isolation_rate', 'mean')], yerr=alpha_tab[('false_isolation_rate', 'std')],
                 color='#b91c1c', marker='o', capsize=3, label='benign streams ever flagged (%)')
    ax1.set_xlabel(r'forgetting factor $\alpha$ ($T_{block}=0.4$)')
    ax1.set_ylabel('false isolation rate (%)', color='#b91c1c')
    ax2 = ax1.twinx()
    ax2.errorbar(a, alpha_tab[('mean_detection_delay_msgs', 'mean')], yerr=alpha_tab[('mean_detection_delay_msgs', 'std')],
                 color='#1d4ed8', marker='s', capsize=3, label='detection delay (messages)')
    ax2.set_ylabel('mean detection delay (messages)', color='#1d4ed8')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'trust_alpha_sensitivity.png'), dpi=200)
    print('saved results/trust_evaluation.json')


if __name__ == '__main__':
    main()
