# Within-scan frame separation

- **4335 two-frame scans** across 5 folds
- excluded: 77 scan(s) with 1 frame(s)
- **111 scans (2.6%) are rated differently across their two volumes**

## The test

A predictor that gives one score per scan scores exactly r = 0 here, so any departure from zero is per-frame signal.

- **r(d_label, d_pred) = +0.3337** (95% CI +0.3070 to +0.3599, p = 2.01e-115)
- within-scan label differences sd = 0.2495; prediction differences sd = 0.3734 (149.7% of the label spread)
- on the 111 discordant scans, the prediction difference has the right sign **89.2%** of the time (50% = chance)
- mean absolute error of the difference: 0.7491

## Per fold

| fold | n | discordant | r | 95% CI | sign agree | sd d_pred / sd d_label |
|-----:|--:|-----------:|--:|:-------|-----------:|----------------------:|
| 0 | 897 | 18 | +0.2437 | +0.181 to +0.304 | 83.3% | 160.0% |
| 1 | 858 | 23 | +0.4337 | +0.378 to +0.487 | 91.3% | 130.4% |
| 2 | 810 | 20 | +0.2844 | +0.220 to +0.347 | 95.0% | 145.4% |
| 3 | 842 | 16 | +0.2135 | +0.148 to +0.277 | 68.8% | 181.5% |
| 4 | 928 | 34 | +0.4054 | +0.350 to +0.458 | 97.1% | 151.0% |

## For reference

- averaging each scan's two volumes gives scan-level r = **+0.8081** over 4335 scans
- that is the number comparable with a scan-level model; the per-frame pooled r is computed over twice as many rows and is not on the same scale

