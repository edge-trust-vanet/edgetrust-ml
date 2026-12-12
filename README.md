# EdgeTrust-VANET: Machine Learning Pipeline

Leakage-audited misbehavior detection on public VeReMi traces: feature extraction, trajectory-split benchmark of 14 classifiers, EMA trust evaluation, and export of models to dependency-free C++.

This README describes the corrected pipeline used for the revised manuscript. The earlier 23,970-record dataset (VeReMi + a 5,000-row custom file + 1,500 "V-RADD" rows) and its 14-feature vector are withdrawn. The custom file was generated with numpy and its three trust columns encoded the label (single-feature ROC-AUC 0.96-0.97). The V-RADD rows have no public source. These files, the scripts that used them, and the old figures are kept for reference under `archive/legacy/` and are not used anywhere.

## Data

| Item | Value |
|---|---|
| Source | VeReMi v1.0 (van der Heijden, Lukaseder, Kargl, SecureComm 2018), repetition 0 of each configuration, 44 simulations |
| Messages | 244,562 (51,430 malicious, 193,132 benign) after removing identical and label-conflicting duplicates |
| Streams / trajectories | 6,776 (receiver, sender) streams, 650 trajectories |
| Attacks | Type 1 constant position, 2 constant offset, 4 random position, 8 random offset, 16 eventual stop |
| File | `data/edgetrust_dataset.csv.gz`, described by `data/dataset_manifest.json` (SHA-256, row counts, build commit) |

## Features

Ten features per received message, computed only from the current message, the previous message of the same (receiver, sender) stream, and the receiver position (`scripts/features.py`, `scripts/extract_veremi.py`):

`speed`, `acceleration`, `beacon_interval`, `packet_drop_ratio`, `reception_delay_ms`, `signal_strength`, `claimed_distance`, `displacement_residual`, `heading_motion_diff`, `has_previous`.

Labels, attack metadata, trust scores, attack counters, absolute coordinates and heading are on a forbidden list that the audit enforces. The same features are computed by the OMNeT++ RSU application in `edgetrust-core`.

## Results (5 seeds, trajectory split 70/15/15)

| Model | F1 (%) | FAR (%) | C++ latency / message |
|---|---|---|---|
| XGBoost | 96.81 ± 0.48 | 0.31 | - |
| Random Forest (200 trees) | 96.71 ± 0.54 | 0.28 | 15.5 µs |
| Decision Tree | 95.94 ± 0.56 | 0.67 | 24.1 ns |
| AdaBoost (100 stumps) | 93.22 ± 1.17 | 0.80 | 62.1 ns |
| Logistic Regression | 89.14 ± 1.67 | 0.96 | 17.0 ns |

The EMA trust layer (Random Forest, alpha = 0.9 and T_block = 0.5 selected on validation trajectories) lowers the share of benign senders ever flagged from 5.63% to 2.57%. The detection delay rises from 1.85 to 2.20 messages. All numbers come from `results/*.json`. Latency is measured on the machine named in `results/cpp_inference_benchmark.json`.

## Reproduce

Tested with Python 3.10.12 and the versions pinned in `requirements.txt`. The full run takes about 1 h on 8 CPU cores.

```bash
pip install -r requirements.txt

# 1. Download VeReMi v1 (repetition 0 of each configuration) and extract message-level features
python scripts/extract_veremi.py            # -> data/veremi_extracted.csv
# 2. Build the deduplicated dataset and manifest
python scripts/build_unified_dataset.py     # -> data/edgetrust_dataset.csv.gz, data/dataset_manifest.json
# 3. Leakage audit (fails loudly if a check does not pass)
python scripts/leakage_audit.py             # -> results/leakage_audit_report.json, results/leakage_audit.png
# 4. Five-seed benchmark, cross-density test, feature importance, seed-42 models
python scripts/train_unified_pipeline.py    # -> results/unified_model_metrics.json, results/raw/offline_benchmark/, models/
# 5. EMA trust sweep on validation, scoring on test
python scripts/trust_evaluation.py          # -> results/trust_evaluation.json, results/raw/trust_evaluation/
python scripts/feature_ablation.py          # -> results/feature_ablation.json (needs edgetrust-core sim logs for the transfer columns)
# 6. Export LR / DT / AdaBoost / RF to C++, check against scikit-learn, time it
python scripts/export_cpp_models.py         # -> cpp/edgetrust_models.h, results/cpp_inference_benchmark.json
```

`models/*.pkl`, `cpp/edgetrust_models.h` (about 45 MB because of the Random Forest), and `data/veremi_extracted.csv` are generated files and are not tracked.

## Layout

```
scripts/
  features.py               feature list, label, group column, forbidden columns
  extract_veremi.py         VeReMi download and per-message feature extraction
  build_unified_dataset.py  deduplication, dataset manifest
  splits.py                 trajectory-grouped train/val/test split
  leakage_audit.py          automated leakage checks
  train_unified_pipeline.py 14-model, 5-seed benchmark
  feature_ablation.py       Random Forest retrained on feature subsets
  trust_evaluation.py       EMA trust sweep and evaluation
  export_cpp_models.py      C++ export and benchmark
data/       corrected dataset and manifest
results/    metrics JSON, figures, raw per-seed predictions and sweeps
archive/legacy/  withdrawn data, scripts, figures, dashboard and documents (reference only)
```

## License

MIT, see `LICENSE`.
