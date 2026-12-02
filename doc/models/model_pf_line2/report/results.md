# model_pf_line2 — second-round scored subset, balanced folds

_Generated 2026-12-01 18:15_

## Summary

- **422 predictions** across 5 folds, 174 subjects
- **Pooled r = +0.791** (p = 1.60e-91), Spearman = +0.788
- **r² = 62.51%** of label variance explained
- **standardized RMSE = 0.619**
  - a mean-predictor scores exactly 1.0; this is below 1.0, so the model beats the mean baseline by 38.1%
- prediction sd 0.939 vs label sd 1.151 — predictions span 82% of the label spread

## Per-fold

|   fold |   n |      r |      p |   spearman |   rmse |   label_sd |   std_rmse |
|-------:|----:|-------:|-------:|-----------:|-------:|-----------:|-----------:|
|      0 |  84 | 0.8702 | 0.0000 |     0.8086 | 0.5797 |     1.1714 |     0.4949 |
|      1 |  94 | 0.8128 | 0.0000 |     0.7965 | 0.7154 |     1.1816 |     0.6054 |
|      2 |  84 | 0.6898 | 0.0000 |     0.6935 | 0.8534 |     1.1637 |     0.7334 |
|      3 |  80 | 0.7886 | 0.0000 |     0.7605 | 0.7532 |     1.1317 |     0.6655 |
|      4 |  80 | 0.8320 | 0.0000 |     0.8428 | 0.6270 |     1.1228 |     0.5584 |

## Confound check: scanner_manufacturer

If a grouping variable shifts the label mean, a model that learns only the group offset earns a pooled correlation while carrying no within-group signal.

| group                   |   n |   label mean |   pred mean |   within r |   within p |
|:------------------------|----:|-------------:|------------:|-----------:|-----------:|
| Siemens Healthineers    | 284 |       1.1356 |      1.2549 |     0.8079 |     0.0000 |
| Philips                 |  70 |       1.2714 |      1.1727 |     0.8056 |     0.0000 |
| GE MEDICAL SYSTEMS      |  38 |       1.2632 |      1.6051 |     0.6890 |     0.0000 |
| Philips Medical Systems |  30 |       0.7000 |      0.8629 |     0.8707 |     0.0000 |

- scanner_manufacturer alone explains **1.36%** of label variance (a group-mean lookup would score r = +0.117)
- model pooled r = +0.791 (r² = 62.51%)
- sample-weighted **within-group r = +0.801** (r² = 64.21%)
- **~-1% of the pooled correlation is between-group**, not within

## Figures

### Per-fold correlation and standardized RMSE

![Per-fold correlation and standardized RMSE](per_fold.png)

### Observed vs predicted

![Observed vs predicted](scatter.png)

### Prediction spread and calibration

![Prediction spread and calibration](spread.png)

### Within-scanner_manufacturer signal vs confound

![Within-scanner_manufacturer signal vs confound](groups.png)

