# Running the measurement pipeline

Use Python 3.12 and a fresh virtual environment. Run commands from the repository root. The synthetic demo needs only NumPy and OpenCV. Install the full environment for training and inference.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python -m unittest discover -s tests -v
```

## 1. Detect and calibrate

Place photographs under `data/raw/`. The detector expects two vertical, light-colored strips against a darker background. Each strip corresponds to one trial, ordered from left to right. Use a unique filename stem such as `DEMO1 W1`. Set the physical width to the measured width of one strip.

```bash
python sfi_preprocessing.py --input-folder data/raw --known-width-mm 75
```

Review the overlays under `runs/annotated/` before matching labels. Green points should follow both tape edges. Orange lines mark detected cutoffs. Dashed magenta lines indicate a missing cutoff where the detector used the strip boundary. Gray boxes fall outside the scoring region. Verify that red and blue boxes contain complete prints in the correct order. A missed or extra print can shift every subsequent label in the series.

The index at `runs/dataset.csv` stores each crop's ID, source, trial, series, step, bounding box, full dimensions, filename and pixels per millimeter (PPM). The keystone estimate compares top and bottom widths. A single PPM cannot correct perspective distortion. For each full crop, the detector also writes a preview at 4 px/mm on a 224 × 224 canvas when it fits. Training and inference use the original full PNGs and share the same TensorFlow resize and padding code.

## 2. Match manual measurements

```bash
python collect_excel_targets.py --xlsx data/labels/*.xlsx \
  --dataset-csv runs/dataset.csv --output-csv runs/targets.csv
```

The parser expects an ImageJ Data row in column A, measurement names in column B, and pairs of trial columns starting at C/D for week 1. A missing or mismatched header skips that column while preserving the week number for later columns. The worksheet name before any ` + ` suffix identifies the subject. Verify these conventions for each new source.

| Workbook rows | Ink series | Numbering |
| --- | --- | --- |
| NPL, NTS, NIT | Red (R) | Bottom to top within trial |
| EPL, ETS, EIT | Blue (L) | Bottom to top within trial |

Use `--normal-series L --experimental-series R` to reverse the mapping. The parser keeps complete, positive numeric triplets, traces their source cells and rejects conflicting duplicate values. Check `runs/targets_coverage.csv` for unpaired IDs. If labels already follow the CSV schema, skip extraction. The required columns are `Crop Image ID`, `Paw Length (mm)`, `Toe Spread (mm)` and `Intermediate Toe Spread (mm)`.

For labeled blocks or tables in Google Sheets, install `google-api-python-client google-auth google-auth-oauthlib`, copy `sheets_config.example.json` to `sheets_config.json` and set the URLs and tab filters. The optional reader requests read-only access.

```bash
python collect_google_sheet_targets.py --config sheets_config.json \
  --oauth-client data/client_secret.json --dataset-csv runs/dataset.csv \
  --output-csv runs/targets.csv
```

## 3. Train and audit

```bash
python sfi_modeling.py --dataset-csv runs/dataset.csv \
  --targets-csv runs/targets.csv --crops-folder runs/crops \
  --split-strategy source --seed 42 --output-dir runs/model

python audit_evaluation.py --dataset-csv runs/dataset.csv --model-dir runs/model
```

The first training run needs access to Keras ImageNet weights or an existing cache. Use a fresh output directory for each experiment. The model excludes missing or invalid values, missing crops, exact duplicate files, oversized inputs and labels with intermediate spread greater than total spread. See `excluded_rows_qc.csv` for reasons.

By default, entire source photos stay together. The holdout is chosen by row count among 250 seeded group splits targeting 20%, without consulting the measurement values. Use `--split-strategy prefix` when the first ID token reliably identifies the animal and the goal is to evaluate unseen animals. A random row split permits photo overlap and is only suitable for exploratory comparisons.

A frozen ImageNet EfficientNetB0 produces a pooled vector per crop. The training code computes each vector once and fits a 128-unit ReLU layer, 30% dropout and three linear outputs. Each fold fits its own target scaler on training rows. Adam minimizes Huber loss with a transition at one standardized unit. This limits the influence of large residuals but cannot repair incorrect labels.

Five-fold cross-validation selects the epoch count using the median best validation epoch, with a 60-epoch cap and patience of 8. The final head trains on all development rows. Predictions are converted back to millimeters before scoring. Macro MAE averages the three absolute errors with equal weight. Macro R² averages the three separate coefficients of determination and is undefined when any target is constant.

The audit checks photo separation, compares saved and recomputed scores, and benchmarks predictions against training means by ink color. Review `geometry_review.csv` for paw lengths exceeding the physical diagonal of their padded crop. The audit leaves those rows in the reported evaluation. Correct any annotation or detection errors upstream and use a fresh holdout for future model comparisons.

## 4. Predict new measurements

Process new images into a separate index using the same physical calibration. Review any rows that exceed the trained field of view. Load only trusted local model and scaler files.

```bash
python sfi_preprocessing.py --input-folder data/new --crops-folder runs/new/crops \
  --annotated-folder runs/new/annotated --csv-path runs/new/dataset.csv
python predict_measurements.py --model-dir runs/model \
  --dataset-csv runs/new/dataset.csv --crops-folder runs/new/crops \
  --output-csv runs/new/predictions.csv
```

The prediction CSV contains the crop ID and three measurements in millimeters. Check predictions against manual annotations before using them in any downstream analysis.
