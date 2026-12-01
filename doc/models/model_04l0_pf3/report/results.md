# model_04l0_pf3 per-frame QU_line (clean-clone reproduction)

_Generated 2026-12-01 13:30_

## Summary

- **8747 predictions** across 5 folds, 1243 subjects
- **Pooled r = +0.778** (p = 0.00e+00), Spearman = +0.586
- **r² = 60.58%** of label variance explained
- **standardized RMSE = 0.680**
  - a mean-predictor scores exactly 1.0; this is below 1.0, so the model beats the mean baseline by 32.0%
- prediction sd 0.638 vs label sd 0.679 — predictions span 94% of the label spread

## Per-fold

|   fold |    n |      r |      p |   spearman |   rmse |   label_sd |   std_rmse |
|-------:|-----:|-------:|-------:|-----------:|-------:|-----------:|-----------:|
|      0 | 1797 | 0.7926 | 0.0000 |     0.6161 | 0.4595 |     0.6883 |     0.6675 |
|      1 | 1737 | 0.7937 | 0.0000 |     0.5851 | 0.4449 |     0.6867 |     0.6478 |
|      2 | 1633 | 0.7688 | 0.0000 |     0.5628 | 0.4897 |     0.6794 |     0.7207 |
|      3 | 1702 | 0.7597 | 0.0000 |     0.5840 | 0.4471 |     0.6563 |     0.6812 |
|      4 | 1878 | 0.7791 | 0.0000 |     0.5821 | 0.4671 |     0.6831 |     0.6839 |

## Confound check: scanner_manufacturer

If a grouping variable shifts the label mean, a model that learns only the group offset earns a pooled correlation while carrying no within-group signal.

| group                   |    n |   label mean |   pred mean |   within r |   within p |
|:------------------------|-----:|-------------:|------------:|-----------:|-----------:|
| Siemens Healthineers    | 5560 |       0.3370 |      0.4737 |     0.8062 |     0.0000 |
| Philips                 | 1921 |       0.2332 |      0.3819 |     0.7235 |     0.0000 |
| Philips Medical Systems |  800 |       0.2550 |      0.4035 |     0.7061 |     0.0000 |
| GE MEDICAL SYSTEMS      |  466 |       0.5549 |      0.6817 |     0.6319 |     0.0000 |

- scanner_manufacturer alone explains **1.12%** of label variance (a group-mean lookup would score r = +0.106)
- model pooled r = +0.778 (r² = 60.58%)
- sample-weighted **within-group r = +0.770** (r² = 59.22%)
- **~1% of the pooled correlation is between-group**, not within

## Figures

### Per-fold correlation and standardized RMSE

![Per-fold correlation and standardized RMSE](per_fold.png)

### Observed vs predicted

![Observed vs predicted](scatter.png)

### Prediction spread and calibration

![Prediction spread and calibration](spread.png)

### Within-scanner_manufacturer signal vs confound

![Within-scanner_manufacturer signal vs confound](groups.png)

