# model_pf_sus2 — QU_sus, second-round scored subset

_Generated 2026-12-01 19:48_

## Summary

- **398 predictions** across 5 folds, 249 subjects
- **Pooled r = +0.281** (p = 1.17e-08), Spearman = +0.251
- **r² = 7.90%** of label variance explained
- **standardized RMSE = 1.005**
  - a mean-predictor scores exactly 1.0; this is at or above 1.0, so the model does **not** beat simply predicting the label mean
- prediction sd 0.268 vs label sd 0.467 — predictions span 57% of the label spread

## Per-fold

|   fold |   n |      r |      p |   spearman |   rmse |   label_sd |   std_rmse |
|-------:|----:|-------:|-------:|-----------:|-------:|-----------:|-----------:|
|      0 |  72 | 0.3969 | 0.0006 |     0.3767 | 0.5231 |     0.5487 |     0.9533 |
|      1 |  84 | 0.1441 | 0.1910 |     0.1564 | 0.4610 |     0.4614 |     0.9991 |
|      2 |  89 | 0.2104 | 0.0478 |     0.1743 | 0.4646 |     0.4216 |     1.1020 |
|      3 |  83 | 0.3876 | 0.0003 |     0.3482 | 0.4371 |     0.4746 |     0.9209 |
|      4 |  70 | 0.2288 | 0.0568 |     0.2231 | 0.4629 |     0.4334 |     1.0680 |

## Confound check: scanner_manufacturer

If a grouping variable shifts the label mean, a model that learns only the group offset earns a pooled correlation while carrying no within-group signal.

| group                   |   n |   label mean |   pred mean |   within r |   within p |
|:------------------------|----:|-------------:|------------:|-----------:|-----------:|
| Philips                 | 168 |       1.1024 |      1.1286 |     0.3433 |     0.0000 |
| Siemens Healthineers    | 150 |       1.2100 |      1.2832 |     0.2041 |     0.0122 |
| Philips Medical Systems |  43 |       1.1163 |      1.0953 |     0.3303 |     0.0305 |
| GE MEDICAL SYSTEMS      |  37 |       1.0541 |      1.0661 |    -0.1038 |     0.5410 |

- scanner_manufacturer alone explains **1.47%** of label variance (a group-mean lookup would score r = +0.121)
- model pooled r = +0.281 (r² = 7.90%)
- sample-weighted **within-group r = +0.248** (r² = 6.14%)
- **~12% of the pooled correlation is between-group**, not within

## Figures

### Per-fold correlation and standardized RMSE

![Per-fold correlation and standardized RMSE](per_fold.png)

### Observed vs predicted

![Observed vs predicted](scatter.png)

### Prediction spread and calibration

![Prediction spread and calibration](spread.png)

### Within-scanner_manufacturer signal vs confound

![Within-scanner_manufacturer signal vs confound](groups.png)

