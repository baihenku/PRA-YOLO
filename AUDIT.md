# Offline reproducibility audit

Metrics are percentage points on the 0–100 scale. SD uses n−1. All groups contain seeds 42, 43 and 44.

| Dataset | Split | Model | mAP50 mean ± SD | mAP50:95 mean ± SD |
|---|---|---|---:|---:|
| ds | val | base | 81.87 ± 0.27 | 48.43 ± 0.40 |
| ds | val | gentle | 82.20 ± 0.12 | 48.43 ± 0.01 |
| ds | val | pra | 82.04 ± 0.32 | 48.77 ± 0.27 |
| hr | test | b1 | 90.75 ± 0.66 | 47.16 ± 0.12 |
| hr | test | base | 90.04 ± 2.30 | 46.62 ± 0.74 |
| hr | test | pra | 91.66 ± 0.86 | 47.36 ± 0.20 |
| hr | val | b1 | 95.90 ± 0.63 | 52.46 ± 0.58 |
| hr | val | base | 95.65 ± 0.66 | 50.58 ± 0.42 |
| hr | val | pra | 96.82 ± 0.87 | 51.51 ± 0.83 |

Source archive hashes, QBDR markers, split counts, split list correspondence and Python syntax were checked locally. The metrics were recalculated from archived JSON; model inference and hardware benchmarks were not rerun. Training images and labels were unavailable in the local package.

## Matched-seed comparisons (PRA minus baseline)

| Dataset | Split | Metric | Mean delta | 95% CI | Paired t p |
|---|---|---|---:|---:|---:|
| hr | val | mAP50 | +1.17 | [+0.39, +1.95] | 0.0230 |
| hr | val | mAP50_95 | +0.93 | [-2.13, +4.00] | 0.3201 |
| hr | test | mAP50 | +1.62 | [-3.92, +7.16] | 0.3345 |
| hr | test | mAP50_95 | +0.74 | [-0.90, +2.38] | 0.1915 |
| ds | val | mAP50 | +0.17 | [-1.14, +1.48] | 0.6269 |
| ds | val | mAP50_95 | +0.34 | [-1.26, +1.94] | 0.4576 |

## DsPCBSD+ operating point

Averages across seeds 42–44 at confidence 0.25.

| Model | Precision (%) | Recall (%) | FPPI |
|---|---:|---:|---:|
| base | 74.94 | 77.55 | 0.517 |
| gentle | 75.24 | 76.92 | 0.505 |
| pra | 76.95 | 76.38 | 0.457 |
