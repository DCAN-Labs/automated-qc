# Within-scan frame separation

- **211 two-frame scans** across 5 folds
- **111 scans (52.6%) are rated differently across their two volumes**

## The test

A predictor that gives one score per scan scores exactly r = 0 here, so any departure from zero is per-frame signal.

- **r(d_label, d_pred) = +0.8240** (95% CI +0.7751 to +0.8630, p = 8.93e-64)
- within-scan label differences sd = 1.1331; prediction differences sd = 1.0274 (90.7% of the label spread)
- on the 111 discordant scans, the prediction difference has the right sign **89.2%** of the time (50% = chance)
- mean absolute error of the difference: 0.5688

## Per fold

| fold | n | discordant | r | 95% CI | sign agree | sd d_pred / sd d_label |
|-----:|--:|-----------:|--:|:-------|-----------:|----------------------:|
| 0 | 42 | 20 | +0.8532 | +0.742 to +0.919 | 95.0% | 101.1% |
| 1 | 47 | 24 | +0.7995 | +0.665 to +0.884 | 83.3% | 96.2% |
| 2 | 42 | 22 | +0.7074 | +0.514 to +0.832 | 90.9% | 79.3% |
| 3 | 40 | 24 | +0.8614 | +0.752 to +0.925 | 79.2% | 75.6% |
| 4 | 40 | 21 | +0.9458 | +0.899 to +0.971 | 100.0% | 101.0% |

## For reference

- averaging each scan's two volumes gives scan-level r = **+0.7806** over 211 scans
- that is the number comparable with a scan-level model; the per-frame pooled r is computed over twice as many rows and is not on the same scale

