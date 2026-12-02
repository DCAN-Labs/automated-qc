# automated-qc

Deep-learning prediction of manual MRI quality-control scores for HBCD data.

Given a set of scans and a CSV of human QC ratings, the pipeline trains a 3D
(or 2D, or frame-aware 4D) regressor to predict those ratings, evaluates it
with subject-level k-fold cross-validation, and reports whether the result is
real — including whether it is merely reproducing a scanner-site effect.

Originally built for T1w/T2w anatomicals; the current work is spin-echo EPI
field maps, which are 4D and need a frame axis the convolution stack has no
native dimension for.

---

## Contents

- [Quick start](#quick-start)
- [Setting up on MSI](#setting-up-on-msi)
- [How the pipeline fits together](#how-the-pipeline-fits-together)
- [Configuration: `config/arguments.txt`](#configuration-configargumentstxt)
- [Preparing labels](#preparing-labels)
- [Input dimensionality and the frame axis](#input-dimensionality-and-the-frame-axis)
- [What the QC scores describe](#what-the-qc-scores-describe)
- [Network and training options](#network-and-training-options)
- [Running a cross-validation sweep](#running-a-cross-validation-sweep)
- [Analysing results](#analysing-results)
- [Results so far](#results-so-far)
- [Pitfalls](#pitfalls)
- [Model naming schema](#model-naming-schema)
- [TensorBoard](#tensorboard)
- [Repository layout](#repository-layout)

---

## Quick start

For someone who has the repo cloned, a venv built and labels in hand:

```bash
export AUTO_QC_HOME=$HOME/projects/automated-qc
cd $AUTO_QC_HOME

cp config/arguments.example.txt config/arguments.txt
#   edit: replace every <x500>, set MODEL_NAME, FOLDER, RAW_CSV

sbatch --export=ALL,AUTO_QC_HOME=$AUTO_QC_HOME scripts/utils/prepare_stratified_kfolds.sh
#   wait for it, then confirm five fold files exist:
ls doc/models/$MODEL_NAME/fold_assignments/fold_*_subset.csv | wc -l

./scripts/utils/submit_4d_kfold.sh          # NOT sbatch -- see Pitfalls
squeue -u $USER
```

When all folds finish:

```bash
python scripts/utils/fmap_results_analyze.py \
  --csv-pattern "doc/models/$MODEL_NAME/${MODEL_NAME}_fold_*.csv" \
  --outdir "doc/models/$MODEL_NAME/report" --title "$MODEL_NAME"
```

---

## Setting up on MSI

Clone into your own `projects` directory, not a shared one — you will build a
virtual environment inside it and do not want it colliding with anyone else's.

```bash
git clone git@github.com:DCAN-Labs/automated-qc.git ~/projects/automated-qc
cd ~/projects/automated-qc
module load python3/3.12.4_anaconda2024.06-1_libmamba
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This is an anaconda *module* plus a plain `venv`. There is no conda environment
and `conda activate` is not part of the workflow.

If the venv already exists, just `source ~/projects/automated-qc/.venv/bin/activate`.

**Keep the venv in your home directory, not on `/scratch.global`.** Scratch
purges at the level of individual files, and it will happily delete files from
inside a venv, leaving an installation that looks present and fails with
errors like `pandas.__file__ is None`. You can keep the *code* on scratch and
point `VENV_PYTHON` at the home venv; that combination is what the current
runs use.

Create a branch for your own work rather than committing to `main`.

---

## How the pipeline fits together

```
   NIfTI tree                manual QC export (.tsv/.csv)
        |                              |
        |   build_fmap_csv.py          |   merge_qc_labels.py
        +------------> manifest -------+------> labelled CSV  (RAW_CSV)
                                                      |
                              prepare_stratified_kfolds.sh
                                                      |
                                        fold_0..k_subset.csv
                                        (full cohort + training/validation flags)
                                                      |
                              submit_4d_kfold.sh  ->  one SLURM job per fold
                                                      |
                                        training.py -> checkpoint + predictions CSV
                                                      |
                              fmap_results_analyze.py / frame_separation.py
                                                      |
                                        report/results.md + figures
```

Four things worth understanding before you run anything.

**Nothing is staged.** `FOLDER` points straight at a BIDS-nested tree wherever
it lives, and the `scan` column holds each file's path relative to that root.
There is no copying step.

**Each fold CSV contains the whole cohort.** Folds are not disjoint files;
every `fold_N_subset.csv` lists every row, with `training` and `validation`
flags marking which is which. Predictions are written only for validation
rows, so concatenating all folds gives exactly one out-of-fold prediction per
sample.

**Splits are on `subject_id`,** so both directions, both runs and both frames
of a subject's data always land on the same side. Stratification balances the
per-subject mean rating across folds.

**Preprocessed tensors are memoized to disk.** The first epoch is dominated by
building that cache; subsequent epochs and folds reuse it. `CACHE_DIR` is keyed
on model name and fold.

---

## Configuration: `config/arguments.txt`

One `KEY=VALUE` file is read by **both** the shell scripts
(`scripts/utils/load_arguments.sh`) and the Python entry points
(`src/util/arguments.py`), so the two cannot drift apart.

```
PROJECT_DIR=/users/1/<x500>/projects/automated-qc
SCRATCH_DIR=/scratch.global/<x500>/auto_qc
MODEL_NAME=model_04d0

# ${...} interpolates an earlier key, then the environment
FOLDER=${SCRATCH_DIR}/fmaps/
MODEL_SAVE_LOCATION=${SCRATCH_DIR}/${MODEL_NAME}/${MODEL_NAME}_fold_${FOLD_IDX}.pt
```

Keys map to command line options by lowercasing and swapping underscores for
dashes: `FOLDER` sets `--folder`, `CSV_INPUT_FILE` sets `--csv-input-file`.
Keys with no matching option (`PROJECT_DIR`, `SLURM_*`, `VENV_PYTHON`) are used
only by the shell scripts.

**Precedence: command line > arguments file > built-in default.** A one-off run
overrides a single value without editing shared config:

```bash
python src/training/training.py --arguments-file config/arguments.txt --epochs 5
```

Values are type-checked and validated against each option's `choices` as the
file loads, so a typo fails immediately rather than an hour into a job.
`${FOLD_IDX}` resolves from the environment, which is how one config fans out
across folds. Interpolation only looks *backwards*, so a key must appear below
anything it references; `load_arguments.sh` warns about forward references.

`config/arguments.example.txt` is the tracked template. Your working copy at
`config/arguments.txt` is gitignored, as is anything matching
`config/*.local.txt` — useful for running several configurations side by side:

```bash
sed 's|^MODEL_NAME=.*|MODEL_NAME=my_variant|' config/arguments.txt > config/arguments.variant.local.txt
./scripts/utils/submit_4d_kfold.sh   # with ARGUMENTS_FILE=... in the environment
```

Two things the arguments file deliberately cannot do:

- **`#SBATCH` directives.** `sbatch` parses those before the script body runs.
  `submit_4d_kfold.sh` reads `SLURM_ACCOUNT` / `SLURM_MEM` / `SLURM_TIME` and
  passes them as command line flags, which override the in-file directives.
- **Bootstrap its own location.** Each script keeps one overridable default,
  `AUTO_QC_HOME` (defaults to `$HOME/projects/automated-qc`). Set it explicitly
  whenever the repo lives anywhere else.

### Key reference

**Environment and SLURM**

| key | meaning |
|---|---|
| `PROJECT_DIR` | repo root; most other paths interpolate from it |
| `VENV_PYTHON` | interpreter the jobs run; keep it on home storage |
| `SCRATCH_DIR` | where checkpoints and caches go |
| `LOG_DIR` | job stdout/stderr |
| `SLURM_ACCOUNT`, `SLURM_EMAIL` | passed to `sbatch` |
| `SLURM_GPU_PARTITION`, `SLURM_GPU_GRES` | e.g. `a100-4,a100-8`, `gpu:a100:1` |
| `SLURM_MEM`, `SLURM_TIME`, `SLURM_CPUS_PER_TASK` | resource request |

**Identity and data**

| key | meaning |
|---|---|
| `MODEL_NAME` | names the outputs, the cache and the fold directory |
| `MODEL_DIR` | where predictions, plots and reports land |
| `FOLDER` | root of the image tree; may be flat or BIDS-nested |
| `FILE_PATTERN` | e.g. `*_epi.nii.gz` |
| `RAW_CSV` | the labelled CSV that fold assignment reads |
| `FOLD_ASSIGNMENTS_DIR`, `K_FOLDS`, `RANDOM_SEED` | cross-validation setup |
| `CSV_INPUT_FILE` | the per-fold CSV; uses `${FOLD_IDX}` |

**Outputs**

`MODEL_SAVE_LOCATION`, `PLOT_LOCATION`, `CSV_OUTPUT_FILE`, `TB_RUN_DIR`,
`CACHE_DIR` — all keyed on `${MODEL_NAME}` and `${FOLD_IDX}`, so changing the
model name gives a clean set and never overwrites an earlier run.

**Shape and frames** — `INPUT_MODE`, `ALLOW_MIXED_DIMS`, `DIM_SURVEY_LIMIT`,
`TARGET_SHAPE`, `NUM_FRAMES`, `SPLIT_FRAMES`, `FRAME_MODE`, `TEMPORAL_POOL`,
`FRAME_SELECTION`, `FRAME_PADDING`, `NORMALIZE`. See below.

**Scoring** — `LABEL_SCOPE`, `PREDICTION_SCOPE`. See below.

**Network** — `MODEL`, `NET_CHANNELS`, `NET_STRIDES`, `NET_KERNEL_SIZE`,
`NET_NUM_RES_UNITS`, `NET_DROPOUT`, `NET_ACT`, `NET_NORM`, `NET_BIAS`.

**Training** — `OPTIMIZER`, `LR`, `SCHEDULER`, `BATCH_SIZE`, `EPOCHS`,
`NUM_WORKERS`, `USE_AMP`, `USE_TRAIN_VALIDATION_COLS`, `USE_WEIGHTED_LOSS`,
`WEIGHT_POWER`, `WEIGHT_CLIP`, `WEIGHT_NORMALIZE`, `AUGMENT`,
`PRETRAINED_WEIGHTS`.

---

## Preparing labels

`RAW_CSV` must have, at minimum, `subject_id`, `scan` (path relative to
`FOLDER`) and `QU_motion` (the rating to predict, whatever metric it actually
holds). Per-frame label sets add `frame_index`.

Three routes, depending on what you were given.

### 1. A BIDS tree and no ratings yet

```bash
python scripts/utils/build_fmap_csv.py /path/to/tree --output data/<model>/manifest.csv
```

Emits the expected columns with `QU_motion` empty. `--dummy-labels` fills it
with random values for a pipeline smoke test; a model trained on those should
score r ≈ 0, and anything higher means something is leaking.

### 2. A standard QC export

```bash
python scripts/utils/merge_qc_labels.py MANIFEST.csv LABELS.tsv OUT.csv \
    --label-column QU_line [--frame-column frame] [--check-frames "$FOLDER"]
```

Joins on filename basename. `--frame-column` expects *long* format — one row
per volume with a column holding the volume index. `--check-frames` reads NIfTI
headers and reports ratings that reference a volume the file does not have.

### 3. A second-round review export

The files in `hbcd_scored_artifacts/` are not plain label exports. They are
model outputs sent back for re-review, so they carry `predicted`, `fold` and
`dev` columns alongside the new ratings, the ratings are *wide*
(`frame1`/`frame2` as columns), and there is no filename column to join on.

```bash
python scripts/utils/reshape_review_tsv.py MANIFEST.csv REVIEW.tsv OUT.csv \
    --second-rater "Don's manual score" --source-label review.tsv
```

Joins on `(subject_id, session_id, run_id, dir)` against the manifest, melts
the frame columns into rows, and reports three things you need before
training: the per-frame discordance rate, the inter-rater correlation where a
second rater is present, and a warning that the scans were selected by model
error.

> **`dev` means the scans were chosen because an earlier model got them wrong.**
> Metrics computed on such a subset do not transfer to the full cohort in
> either direction — selection for difficulty depresses performance, while the
> wider label spread inflates correlation.

---

## Input dimensionality and the frame axis

`INPUT_MODE` decides how image files are read.

| value | meaning |
|---|---|
| `auto` | inspect the NIfTI headers and decide |
| `2d` | single-slice images |
| `3d` | one volume per file |
| `4d` | several volumes per file |

`auto` counts axes with extent greater than one rather than trusting `dim0`, so
a file declaring 4D while holding a single volume is read as 3D, and a volume
shaped `(X, Y, 1)` is read as 2D. In the HBCD field map cohort, 77 of 4412
files are in the first category.

Detection is a property of the **cohort**, not of individual files: the
network's spatial rank is fixed when the model is built. A mixed cohort is
therefore an error, with the distribution printed, unless `ALLOW_MIXED_DIMS=true`
tells it to take the majority. `DIM_SURVEY_LIMIT` caps how many headers are
read; `0` reads all of them.

An explicit mode is honoured even when the data disagrees — you get a warning,
not a failure, because forcing a mode is sometimes the point. Note that the
HBCD field map cohort is mixed, so `INPUT_MODE=auto` fails on it unless
`ALLOW_MIXED_DIMS=true`; the committed runs set `4d` explicitly.

`2d` builds a 2D network and `TARGET_SHAPE` then takes two values rather than
three. `MODEL=AlexNet` is 3D-only; use `MODEL=Regressor`.

The survey lives in `src/data_sets/dims.py`;
`scripts/utils/inspect_4d_dims.py` is the standalone version to run before
training, and `inspect_4d_dims_fsl.sh` is an `fslhd` equivalent needing no venv.

### Handling the frame axis

There is no `nn.Conv4d`, and MONAI's convolution factory registers only 1/2/3
spatial dimensions, so a 4D file reaches the network one of three ways.

- `FRAME_MODE=pool` (default) encodes each frame with a shared 3D backbone and
  pools the per-frame predictions. Handles a variable frame count, and at one
  frame it is identical to the original 3D model, so 3D checkpoints load
  directly via `PRETRAINED_WEIGHTS`. The effective forward batch is
  `BATCH_SIZE × NUM_FRAMES`.
- `FRAME_MODE=channels` feeds frames as conv input channels. Cheaper, but needs
  a fixed frame count across every scan and cannot reuse a 1-channel checkpoint.
- `SPLIT_FRAMES=true` makes each frame an independent 3D sample. The forward
  pass matches `pool`, but the loss does not:

| | `FRAME_MODE=pool` | `SPLIT_FRAMES=true` |
|---|---|---|
| loss | `(mean(p1, p2) − y)²` | `(p1 − y)² + (p2 − y)²` |
| samples | one per file | one per frame (~2×) |
| network | `FrameWiseRegressor` wrapper | plain 3D regressor |

Frame counts come from the NIfTI header rather than `NUM_FRAMES`, so a file
carrying a single volume yields one sample instead of a duplicated pair.

Splitting interacts with normalization: a sliced frame is a 3D array, so
`NORMALIZE=global` becomes per-frame and erases intensity differences between
frames. `NORMALIZE=shared` keeps whole-acquisition statistics, making split
frames numerically identical to the planes of a pooled run — so a comparison
between the two isolates the loss change alone. `NORMALIZE=per_frame` is always
per frame.

---

## What the QC scores describe

Two settings, deliberately separate from how frames reach the network. How
volumes get into the model and what the ratings describe are different
questions.

**`LABEL_SCOPE`** — what one manual rating covers.

- `scan`: one rating for the whole file. When frames are split they each
  inherit it.
- `frame`: one rating per volume. Requires a `frame_index` column in `RAW_CSV`.

> **Do not use `SPLIT_FRAMES=true` with labels that are really scan-level.**
> Training each volume against a duplicated label took `QU_line` from r = 0.751
> to 0.470. If `reshape_review_tsv.py` reports 0% discordance, the labels are
> scan-level in substance however they are stored, and the run should be
> `LABEL_SCOPE=scan` with `SPLIT_FRAMES=false`.

**`PREDICTION_SCOPE`** — what the output CSV reports.

- `scan`: one score per file, averaging its volumes.
- `frame`: each volume's own prediction, one row per volume.
- `both`: per-volume rows plus the scan-level mean, which carries an empty
  `frame_index`.

Averaging makes per-volume prediction differences identically zero, so any
measure of whether the model separates the two volumes needs `frame` or `both`.

> **Known bug:** `PREDICTION_SCOPE=both` silently degrades to `frame` when the
> input CSV already has a `frame_index` column — which is exactly when you
> would use it. The scan-level rows are computed and then dropped on the join
> (`add_predicted_values` in `src/inference/make_predictions.py` skips the
> row-expansion branch when the column is already present). Until it is fixed,
> use `frame` and average afterwards; the scan-level value is just the mean of
> a scan's frame predictions.

---

## Network and training options

The MONAI `Regressor` is configurable from the arguments file: `NET_CHANNELS`,
`NET_STRIDES`, `NET_KERNEL_SIZE`, `NET_NUM_RES_UNITS`, `NET_DROPOUT`,
`NET_ACT`, `NET_NORM`, `NET_BIAS`. Leaving a value empty keeps MONAI's own
default rather than pinning it here. `MODEL=AlexNet` has a fixed architecture
and warns that it is ignoring these.

Channel depth has to suit the input. The `260×320×320` anatomical default was
seven stages and six stride-2 downsamples; at `96×96×64` the Z axis supports
about five before collapsing to a single voxel.

### Loss weighting

`USE_WEIGHTED_LOSS=true` weights a label value with count `n` by
`n ** -WEIGHT_POWER`.

`WEIGHT_POWER=1.0` is plain inverse frequency, and it is worth being explicit
about what that implies: every **distinct** label value receives the same total
weight, so the loss-optimal constant prediction becomes the mean of the value
*set* rather than of the sample distribution. For `QU_line`, whose values are
`{0, 0.3, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0, 2.7, 3.0}`, that optimum is 1.42
against a data mean of 0.31 — which is why predictions from the weighted runs
sat near 1.0 and why `standardized_rmse` could never look good. A value rated
once also outweighs one rated 3459 times by 3459×.

`0.5` keeps minority emphasis while cutting that ratio to `sqrt(n)`. `0.0` is
uniform, equivalent to plain MSE. `WEIGHT_CLIP` caps any weight at a multiple
of the median; `WEIGHT_NORMALIZE` puts the loss back on the MSE scale without
moving the optimum, though it does change gradient magnitude, so revisit `LR`.

### Augmentation

`AUGMENT=true` applies random left-right flips and small affine jitter to
training samples only, **after** the disk cache, so each epoch sees a fresh
perturbation. (Before this was fixed, augmentation ran before memoization: one
random perturbation per sample was frozen into the cache on the first epoch and
replayed for every epoch and every fold thereafter.)

Measured effect so far: r = 0.749 → 0.751, which is inside run-to-run noise.
Augmentation has not been shown to help.

### Warm starting

`PRETRAINED_WEIGHTS` points at a checkpoint to fine-tune from. On a small
labelled subset this is worth a lot — about +0.116 in r on 174 subjects.

**Fold alignment matters.** To keep the evaluation honest, fold *k* must start
from a checkpoint that never saw fold *k*'s validation subjects, which means
reusing the pretraining run's fold assignments rather than building fresh ones.
Those inherited folds will look unbalanced on a subset; that is correct, not a
bug.

---

## Running a cross-validation sweep

```bash
export AUTO_QC_HOME=/path/to/automated-qc
export ARGUMENTS_FILE=$AUTO_QC_HOME/config/arguments.txt   # optional
```

**1. Measure the cohort.** Settles `TARGET_SHAPE` and `NUM_FRAMES`; the
defaults in `dsets.py` are placeholders.

```bash
python scripts/utils/inspect_4d_dims.py "$FOLDER" --pattern '*_epi.nii.gz'
```

**2. Build fold assignments.**

```bash
sbatch --export=ALL,AUTO_QC_HOME=$AUTO_QC_HOME scripts/utils/prepare_stratified_kfolds.sh
```

The script verifies its own output — it checks the Python exit status and
counts the fold files, rather than reporting success because the last `echo`
succeeded. Check the balance before spending GPU hours:

```bash
python - <<'PY'
import pandas as pd, glob, os
for f in sorted(glob.glob(os.environ['FOLD_ASSIGNMENTS_DIR'] + '/fold_*_subset.csv')):
    d = pd.read_csv(f); v = d[d['validation'] == 1]
    print(os.path.basename(f), 'val_rows=%d val_subjects=%d' % (len(v), v['subject_id'].nunique()))
PY
```

Expect roughly equal counts, unless you are deliberately inheriting folds from
a pretraining run.

**3. Submit.**

```bash
./scripts/utils/submit_4d_kfold.sh
```

Run it **directly**. It is a submitter, not a job. Check the printed lines show
`fold_0_subset.csv` through `fold_4_subset.csv`, not the same file repeated.

**4. Watch.**

```bash
squeue -u $USER
sacct -X --starttime=today --format=JobID%12,JobName%24,State,ExitCode,Elapsed
```

`COMPLETED 0:0` is necessary but not sufficient — confirm the prediction CSVs
exist and have the row count you expect.

---

## Analysing results

| tool | what it answers |
|---|---|
| `fmap_results_analyze.py` | pooled and per-fold r, standardized RMSE, scanner confound, calibration |
| `frame_separation.py` | does the model distinguish the volumes within a scan? |
| `summarize_fmap_qc.R` | all models side by side, base R, no packages needed |
| `doc/analysis/fmap_qc_results.qmd` | rendered report with screening thresholds and ROC |

```bash
python scripts/utils/fmap_results_analyze.py \
  --csv-pattern 'doc/models/<model>/<model>_fold_*.csv' \
  --log-pattern 'scripts/utils/logs/<model>-fold_*-<jobid prefix>*.out' \
  --outdir doc/models/<model>/report --title '<model>'

python scripts/utils/frame_separation.py \
  --csv-pattern 'doc/models/<model>/<model>_fold_*.csv' \
  --out doc/models/<model>/report/frame_separation.md

Rscript scripts/utils/summarize_fmap_qc.R /path/to/repo

quarto render doc/analysis/fmap_qc_results.qmd -P models:"model_a,model_b"
```

Pin the log pattern to the right job-ID prefix, or a cancelled resubmission
will be read as if it were the real run.

### Reading the numbers honestly

**`standardized_rmse` is the test that matters.** It is RMSE divided by the
label standard deviation, so a predictor that always guesses the mean scores
exactly 1.000. A model can have a significant correlation and still be above
1.0 — that means it is useless as a predictor, and it has happened three times
on `QU_sus`.

**Correlations across different units are not comparable.** A per-frame figure
is computed over ~8747 rows and a per-scan figure over ~4412. Averaging each
scan's volumes puts models on the same footing; `frame_separation.py` prints
that scan-level number for you. This mistake has been made repeatedly in this
project, in both directions.

**Correlations across different populations are not comparable either.** The
second-round review subsets have label sd ≈ 1.15 against the full cohort's
0.679, because they were selected for difficulty. Higher spread mechanically
raises r.

**Run-to-run noise is about ±0.015 in r** at full-cohort size, established by
running the same configuration twice from independent clones. Smaller
differences are not evidence of anything. On a few-hundred-scan subset the band
is far wider.

**Check the scanner confound.** If scanner identity shifts the label mean, a
model that learns nothing but the site still earns a pooled correlation. The
report prints what a scanner-mean lookup alone would score and the
sample-weighted within-scanner r. One early `QU_sus` model scored *below* the
lookup.

---

## Results so far

Out-of-fold, subject-level 5-fold CV. Scan-level figures unless noted.

### `QU_line` — works

| model | population | r | std_rmse | note |
|---|---|---|---|---|
| `model_04l0_w05` | 4412 scans | 0.749 | 0.675 | loss fix |
| `model_04l0_w05aug` | 4412 scans | 0.751 | 0.699 | + augmentation |
| `model_04l0_split` | 4412 scans | 0.470 | 1.319 | scan labels split across frames — the failure mode |
| `model_04l0_pf2` | 8747 frames | 0.786 | 0.655 | per-frame; 0.817 at scan level |
| `model_04l0_pf3` | 8747 frames | 0.778 | 0.680 | clean-clone reproduction; 0.808 at scan level |
| `model_pf_line` | 211 scans | 0.897 | — | warm-started from `model_04l0_w05aug` |
| `model_pf_line2` | 211 scans | 0.781 | 0.619 | same subset from scratch |

As a screen it is strong: AUC 0.969 for severe cases, flagging 20.8% of scans
catches 98.4% of them. Scanner explains ~1% of label variance and the
within-scanner correlation matches the pooled one, so it is not a site proxy.

It also resolves individual volumes — on the scans whose two frames are rated
differently, it picks the worse one correctly 89% of the time, and on genuinely
per-frame labels its prediction differences are correctly scaled (91% of the
label spread).

Known weakness: predictions are biased high by a constant (+0.12 to +0.14),
reproducibly across runs. A constant offset removes most of it, and it shifts
every screening threshold you would derive.

### `QU_sus` — negative result, label-limited

| model | population | r | std_rmse |
|---|---|---|---|
| `model_04s0_w05` | 4412 scans | 0.148 | 1.051 |
| `model_04s0r` | 4412, scanner-residualized | 0.151 | 1.016 |
| `model_pf_sus2` | 398 scans, second-round labels | 0.281 | 1.005 |

All three fail to beat predicting the mean, and screening does not rescue it:
AUC ≈ 0.63 at every threshold.

The reason is the labels. Two experienced raters on the same scans correlate at
**r = 0.493**, agree exactly 8.8% of the time, and differ by MAE 0.79 against a
label sd of 0.47 — the typical disagreement between humans is larger than the
spread of the ratings. The best model is already at 57% of that ceiling. More
epochs, more data and better architectures cannot move a target this noisy;
`QU_sus` needs a rubric raters can agree on before it needs another model.

### `QU_cutoff` — not attempted

44 non-zero labels in 4335, a 1.0% base rate, about 9 positives per validation
fold. No second-round scoring exists. At this prevalence it is a detection
problem wanting AUC and precision-at-recall, not a regression.

---

## Pitfalls

Every one of these has cost real time.

**Do not `sbatch` the submitter.** `submit_4d_kfold.sh` runs on the login node.
Queuing it as a job means it fires a second full sweep whenever it is finally
scheduled, which then collides with the first over the disk cache
(`sqlite3.OperationalError: locking protocol`) and overwrites completed results.

**Set `AUTO_QC_HOME` when the repo is not at `$HOME/projects/automated-qc`.**
Every script defaults to that path.

**`/scratch.global` purges individual files.** It will delete files from inside
a venv and tracked files from inside a git clone. Keep the venv on home
storage, and `git status` before assuming a wall of deletions is yours.

**Results under `doc/models/model_04*/` are gitignored** by `data/model_04*/`
and `doc/models/model_04*/`. Committing them needs `git add -f`, and it is easy
to finish a sweep believing it is saved when it is not.

**`git update-index --chmod=+x` does not touch the working tree.** Run `chmod`
as well, and re-adding a file later with the old mode on disk silently reverts
the bit.

**Give each run its own `MODEL_NAME`.** Outputs, checkpoints and cache are all
keyed on it; reusing a name overwrites a previous run's results in place.

**Prediction CSVs are written at the end of training.** A job that is cancelled
at 95% leaves nothing behind.

**`COMPLETED 0:0` does not mean it worked.** A shell script exits with the
status of its last command, which is why `prepare_stratified_kfolds.sh` now
counts its own output files. Check artifacts, not exit codes.

---

## Model naming schema

`model_##{r/s}#`

- `##` — a unique combination of hyperparameters and dataset size. As of June
  2026 the stable anatomical iteration is `02`; field map work is `04`.
- `{r/s}` — preprocessing. `r` is registration, `s` is skull-stripping, `rs` is
  both, absent means neither. Rigid+affine registration without skull-stripping
  performs best, so `r` is the stable configuration.
- `#` — job iteration after ground-truth corrections or codebase changes.

Field map models add a metric letter and a variant suffix: `model_04l0_pf3` is
the fourth-generation field map model, `l` for `QU_line`, `pf` for per-frame,
third run. `s` is `QU_sus` and `c` is `QU_cutoff`.

---

## TensorBoard

Logs are written to:

```
$PROJECT_DIR/src/training/runs/<tb_prefix>/<time_str>-trn_cls-<comment>/
$PROJECT_DIR/src/training/runs/<tb_prefix>/<time_str>-val_cls-<comment>/
```

On the cluster:

```bash
cd ~/projects/automated-qc/src/training
~/projects/automated-qc/.venv/bin/tensorboard --logdir=runs --port=6006 --bind_all
```

On your local machine:

```bash
ssh -L 6006:localhost:6006 <x500>@<your-cluster-hostname>
```

Then open <http://localhost:6006>. Keep the tunnel open while monitoring; if
6006 is taken, pick another port on both ends. MSI's OnDemand portal is an
alternative to the tunnel.

---

## Repository layout

```
config/          arguments.example.txt (tracked) and your gitignored copy
data/            label CSVs and manifests, one directory per model
doc/
  1_DATASET_PREPARATION.md
  2_STRATIFIED_KFOLD_WORKFLOW.md
  3_TRAINING_RESULTS_OVERVIEW_USAGE.md
  analysis/      Quarto reports
  models/        per-model predictions, plots and report/
scripts/
  config/        SLURM job scripts
  utils/         CLI tools, submitters, analysis
src/
  data_sets/     dataset, caching, dimensionality survey, fold preparation
  inference/     prediction writing
  models/        regressor, frame-wise wrapper
  training/      training loop and entry point
  util/          arguments, disk cache, logging
```
