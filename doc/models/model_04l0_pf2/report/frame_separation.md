# Within-scan frame separation

- **4335 two-frame scans** across 5 folds
- excluded: 77 scan(s) with 1 frame(s)
- **111 scans (2.6%) are rated differently across their two volumes**

## The test

A predictor that gives one score per scan scores exactly r = 0 here, so any departure from zero is per-frame signal.

- **r(d_label, d_pred) = +0.3050** (95% CI +0.2778 to +0.3318, p = 1.61e-95)
- within-scan label differences sd = 0.2495; prediction differences sd = 0.3490 (139.9% of the label spread)
- on the 111 discordant scans, the prediction difference has the right sign **91.0%** of the time (50% = chance)
- mean absolute error of the difference: 0.8236

## Per fold

| fold | n | discordant | r | 95% CI | sign agree | sd d_pred / sd d_label |
|-----:|--:|-----------:|--:|:-------|-----------:|----------------------:|
| 0 | 897 | 18 | +0.2880 | +0.227 to +0.347 | 83.3% | 153.1% |
| 1 | 858 | 23 | +0.4034 | +0.346 to +0.458 | 95.7% | 127.2% |
| 2 | 810 | 20 | +0.3091 | +0.245 to +0.370 | 95.0% | 143.9% |
| 3 | 842 | 16 | +0.2296 | +0.165 to +0.293 | 93.8% | 175.2% |
| 4 | 928 | 34 | +0.2643 | +0.203 to +0.323 | 88.2% | 124.2% |

## For reference

- averaging each scan's two volumes gives scan-level r = **+0.8168** over 4335 scans
- that is the number comparable with a scan-level model; the per-frame pooled r is computed over twice as many rows and is not on the same scale

