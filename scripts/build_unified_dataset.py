"""Build the EdgeTrust-VANET training dataset from the extracted VeReMi messages.

The dataset is VeReMi-only. Earlier versions also mixed in
`data/vanet_malicious_nodes.csv` (5,000 tabular records whose trust columns are
a function of the label and whose other columns are uniform random noise) and
1,500 records generated with numpy and labelled "V-RADD"; both were removed
(see docs/DATASET_PROVENANCE.md).

Output:
  data/edgetrust_dataset.csv.gz
  data/dataset_manifest.json   (row counts, SHA-256, git commit, feature list)
"""

import hashlib
import json
import os
import subprocess

import pandas as pd

from features import FEATURES, GROUP_COLUMN, LABEL

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE_DIR, 'data', 'veremi_extracted.csv')
OUT = os.path.join(BASE_DIR, 'data', 'edgetrust_dataset.csv.gz')
MANIFEST = os.path.join(BASE_DIR, 'data', 'dataset_manifest.json')

META = ['source_dataset', 'simulation_id', 'attack_config', 'traffic_density',
        'attacker_probability', 'repetition', 'node_id', 'trajectory_id',
        'observer_id', 'message_id', 'rcv_time', 'attack_name']


def git_commit():
    try:
        return subprocess.check_output(['git', '-C', BASE_DIR, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def main():
    df = pd.read_csv(SRC)
    df = df[META + FEATURES + [LABEL]].dropna(subset=FEATURES + [LABEL])
    n_raw = len(df)
    # Simulations of the same traffic slice replay identical benign trajectories;
    # keep one copy of each identical (trajectory, time, features) message and drop
    # the few identical messages that carry conflicting labels.
    key = [GROUP_COLUMN, 'rcv_time'] + FEATURES
    df = df.drop_duplicates(key + [LABEL])
    df = df[~df.duplicated(key, keep=False)]
    df.to_csv(OUT, index=False, compression={'method': 'gzip', 'mtime': 0})
    sha = hashlib.sha256(open(OUT, 'rb').read()).hexdigest()
    manifest = {
        'file': os.path.relpath(OUT, BASE_DIR),
        'sha256': sha,
        'built_from_commit': git_commit(),
        'source': 'VeReMi v1.0 (van der Heijden et al., SecureComm 2018), repetition 0 of all 45 configurations',
        'rows_before_deduplication': int(n_raw),
        'rows': int(len(df)),
        'malicious_rows': int(df[LABEL].sum()),
        'benign_rows': int((df[LABEL] == 0).sum()),
        'sender_streams': int(df.node_id.nunique()),
        'trajectories': int(df[GROUP_COLUMN].nunique()),
        'simulations': int(df.simulation_id.nunique()),
        'rows_per_attack': df.groupby('attack_name').size().to_dict(),
        'features': FEATURES,
        'group_column': GROUP_COLUMN,
        'label': LABEL,
    }
    json.dump(manifest, open(MANIFEST, 'w'), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
