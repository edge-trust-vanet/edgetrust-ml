"""Head-to-head comparison with re-implemented baseline paradigms on the same
trajectory-disjoint VeReMi splits (five seeds).

Baselines are our own implementations of the detection idea of each cited
work, not the original authors' code:
  - PKI only: signature verification accepts every authenticated insider.
  - Plausibility checks + k-NN (VeReMi paper): kinematic rule OR k-NN.
  - Random Forest on plausibility-check outputs (So et al.).
  - Beta trust only: per-stream Beta reputation fed by the kinematic rule.
  - MLP on the ten features.
  - Kinematic rule only (EdgeTrust Tier 1).
  - EdgeTrust: Random Forest + EMA trust (alpha=0.9, T_block=0.5).
k-NN, MLP and Random Forest probabilities are those of the offline benchmark
(results/raw/offline_benchmark). Output: results/baselines.json
"""
import json, os, pickle, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(BASE), 'edgetrust-core', 'scripts'))
from features import FEATURES, LABEL  # noqa: E402
from splits import group_split  # noqa: E402
from evaluate_simulation import A_MAX, EPS_D, HEADING_MAX, V_MAX  # noqa: E402

SEEDS = [42, 7, 1234, 2024, 31337]
RAW = os.path.join(BASE, 'results', 'raw', 'offline_benchmark')
PLAUS = ['displacement_residual', 'heading_motion_diff', 'claimed_distance']


def rule_flags(d):
    dt = d['beacon_interval'].values
    f = np.stack([d['speed'].values > V_MAX,
                  np.abs(d['acceleration'].values) > A_MAX,
                  (d['has_previous'].values == 1) & (d['displacement_residual'].values > 0.5 * A_MAX * dt ** 2 + EPS_D),
                  d['heading_motion_diff'].values > HEADING_MAX], axis=1)
    return f


def plaus_X(d):
    return np.hstack([rule_flags(d).astype(float), d[PLAUS].values])


def per_stream(keys, values, update, init):
    out = np.zeros(len(values), dtype=bool); state = {}
    for i, (k, v) in enumerate(zip(keys, values)):
        s = update(state.get(k, init), v); state[k] = s; out[i] = s[-1]
    return out


def beta_trust(keys, fail):
    def up(s, f):
        a, b = s[0] + (not f), s[1] + bool(f)
        return (a, b, a / (a + b) < 0.5)
    return per_stream(keys, fail, up, (1.0, 1.0, False))


def ema_trust(keys, p, alpha=0.9, t_block=0.5, t0=0.5):
    def up(s, pi):
        t = alpha * s[0] + (1 - alpha) * (1 - pi)
        return (t, t < t_block)
    return per_stream(keys, p, up, (t0, False))


def score(y, f, keys):
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
    fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    d = pd.DataFrame({'k': keys, 'y': y, 'f': f})
    st = d.groupby('k').agg(mal=('y', 'max'), flag=('f', 'max'))
    delays = []
    for _, g in d[d.y == 1].groupby('k', sort=False):
        hit = np.flatnonzero(g.f.values)
        if len(hit): delays.append(hit[0] + 1)
    return {'accuracy': (tp + tn) / len(y) * 100, 'precision': p * 100, 'recall': r * 100,
            'f1': 2 * p * r / max(1e-12, p + r) * 100, 'fpr': fp / max(1, fp + tn) * 100,
            'attacker_streams_detected': len(delays) / max(1, int(st.mal.sum())) * 100,
            'mean_detection_delay_msgs': float(np.mean(delays)) if delays else None,
            'benign_streams_flagged': float(st[st.mal == 0].flag.mean() * 100)}


def single_row_us(fn, rows, n=200, reps=3):
    best = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for i in range(n): fn(rows[i:i + 1])
        best.append((time.perf_counter() - t0) / n * 1e6)
    return float(np.median(best))


def main():
    df = pd.read_csv(os.path.join(BASE, 'data', 'edgetrust_dataset.csv.gz'))
    per_seed = {}; extra = {}
    for s in SEEDS:
        tr, _, te = group_split(df, seed=s)
        pr = pd.read_csv(os.path.join(RAW, f'seed_{s}', 'predictions.csv.gz'))
        te = te.merge(pr[['node_id', 'rcv_time', 'Random_Forest', 'K-Nearest_Neighbors', 'MLP_Neural_Network']],
                      on=['node_id', 'rcv_time'], how='inner', validate='one_to_one')
        assert len(te) == len(pr), (len(te), len(pr))
        te = te.sort_values(['node_id', 'rcv_time']).reset_index(drop=True)
        y, keys = te[LABEL].values, te['node_id'].values
        rule = rule_flags(te).any(axis=1)
        so = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, n_jobs=-1, random_state=s)
        so.fit(plaus_X(tr), tr[LABEL].values)
        p_so = so.predict_proba(plaus_X(te))[:, 1]
        flags = {
            'PKI only': np.zeros(len(te), dtype=bool),
            'Plausibility + k-NN': rule | (te['K-Nearest_Neighbors'].values >= 0.5),
            'Random Forest on plausibility checks': p_so >= 0.5,
            'Beta trust only': beta_trust(keys, rule),
            'MLP': te['MLP_Neural_Network'].values >= 0.5,
            'Kinematic rule only (Tier 1)': rule,
            'EdgeTrust (RF + EMA trust)': ema_trust(keys, te['Random_Forest'].values),
        }
        per_seed[s] = {k: score(y, f, keys) for k, f in flags.items()}
        print(s, {k: round(v['f1'], 2) for k, v in per_seed[s].items()}, flush=True)
        if s == 42:
            Xp = plaus_X(te)
            sc = StandardScaler().fit(tr[FEATURES].values); Xtr = sc.transform(tr[FEATURES].values)
            Xte = sc.transform(te[FEATURES].values)
            rng = np.random.default_rng(s); idx = rng.choice(len(Xtr), 50000, replace=False)
            knn = KNeighborsClassifier(n_neighbors=7).fit(Xtr[idx], tr[LABEL].values[idx])
            mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=s).fit(Xtr, tr[LABEL].values)
            rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, n_jobs=-1, random_state=s).fit(Xtr, tr[LABEL].values)
            kb = lambda m: len(pickle.dumps(m)) / 1024
            r0 = te.iloc[0]
            scalar_rule = lambda _r: (r0.speed > V_MAX or abs(r0.acceleration) > A_MAX or
                                      (r0.has_previous == 1 and r0.displacement_residual > 0.5 * A_MAX * r0.beacon_interval ** 2 + EPS_D)
                                      or r0.heading_motion_diff > HEADING_MAX)
            extra = {'model_size_kb_seed42': {'Plausibility + k-NN': kb(knn), 'Random Forest on plausibility checks': kb(so),
                                              'MLP': kb(mlp), 'EdgeTrust (RF + EMA trust)': kb(rf)},
                     'python_single_row_us_seed42': {
                         'Plausibility + k-NN': single_row_us(knn.predict_proba, Xte),
                         'Random Forest on plausibility checks': single_row_us(so.predict_proba, Xp),
                         'MLP': single_row_us(mlp.predict_proba, Xte),
                         'EdgeTrust (RF + EMA trust)': single_row_us(rf.predict_proba, Xte),
                         'Kinematic rule only (Tier 1)': single_row_us(scalar_rule, Xte, n=20000)}}
    keys_m = list(next(iter(per_seed.values()))['PKI only'].keys())
    summary = {}
    for name in per_seed[SEEDS[0]]:
        summary[name] = {}
        for k in keys_m:
            v = [per_seed[s][name][k] for s in SEEDS if per_seed[s][name][k] is not None]
            summary[name][k] = {'mean': round(float(np.mean(v)), 2), 'std': round(float(np.std(v)), 2)} if v else None
    out = {'seeds': SEEDS, 'split': 'trajectory-disjoint 70/15/15 (splits.group_split)',
           'note': 'Our re-implementations of the detection paradigm of each cited work; not the original code.',
           'summary': summary, 'per_seed': {str(k): v for k, v in per_seed.items()}, **extra}
    json.dump(out, open(os.path.join(BASE, 'results', 'baselines.json'), 'w'), indent=1)
    for n, v in summary.items():
        print(f"{n:40s} " + ' '.join(f"{k}={v[k]['mean'] if v[k] else None}" for k in keys_m))
    print(json.dumps(extra, indent=1))


if __name__ == '__main__':
    main()
