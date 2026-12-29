# Automated rat paw-print measurement

This computer vision pipeline estimates three measurements used in Sciatic Functional Index (SFI) analysis from photographs of inked rat footprints. It detects individual prints with OpenCV, calibrates image scale from the tape width, and uses a multi-output TensorFlow/Keras model to predict **paw length**, **toe spread** and **intermediate toe spread** in millimeters.

| Paired tape strips | Detected prints | Model input |
| :---: | :---: | :---: |
| ![Synthetic photograph with red and blue prints](docs/synthetic-input.png) | ![Detected prints numbered by trial, ink and step](docs/synthetic-detections.png) | ![One blue print centered at the calibrated scale](docs/synthetic-crop.png) |
| Two trials | Eight detections | 224 × 224 pixels |

The example uses synthetic prints. Research photos, annotations, individual predictions and trained weights stay outside the repository.

## Run the demo

With Python 3.12, run the following from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 opencv-python==4.11.0.86
python demo.py
```

Open `runs/demo/annotated/ANNOTATED_DEMO W1.png` to review the detections. The demo checks the eight expected IDs and a calibration of 4 pixels/mm. It also writes the crop index and PNG files. To train and predict on labeled data, follow the [full workflow](docs/running.md).

## Design decisions

- **Preserve physical size.** At 4 pixels/mm, a 30 mm print spans 120 pixels regardless of camera distance. White padding fills a 56 mm square field. Oversized crops are flagged to avoid clipping toes.
- **Handle uneven lighting.** OpenCV estimates local paper color, separates red and blue ink, removes cutoff marks and merges nearby fragments using distances in millimeters.
- **Connect labels to images.** The workbook parser matches each measurement by subject, week, trial, ink series and step. It records the source cells and reports missing or conflicting labels.
- **Limit the effect of large errors.** A frozen EfficientNetB0 backbone feeds a three-output regression head trained with Huber loss. Target scaling is fitted separately in each training fold.

## Evaluation

The evaluation used an existing index of **921 candidate crops from 61 photographs**. Six workbooks provided 571 complete matches. Quality checks retained **535 crops from 48 photographs** after excluding duplicate images, oversized inputs and inconsistent spread labels.

Five-fold cross-validation on 428 crops from 38 photos selected 10 training epochs. The final evaluation held out **107 crops from 10 different photos**. Six subject prefixes appeared in both partitions, so these scores describe performance on new photos of a partly familiar population.

| Measurement | CNN MAE (mm) | CNN R² | Training mean MAE (mm) | Mean by ink color MAE (mm) |
| --- | ---: | ---: | ---: | ---: |
| Paw length | **1.64** | 0.53 | 2.42 | 2.20 |
| Toe spread | 2.54 | 0.61 | 4.92 | **1.97** |
| Intermediate toe spread | 1.56 | 0.49 | 2.50 | **1.27** |
| **Macro average** | **1.91** | **0.54** | **3.28** | **1.81** |

The CNN reduced macro MAE by 42% relative to predicting the overall training mean for each measurement. Ink color is informative because it identifies the experimental or normal series. Predicting each series' training mean gave lower errors for both spreads. For paw length, the CNN improved on that stronger baseline by **25%**.

### What needs review

A geometry audit flagged 67 of 535 crops whose recorded paw length exceeded the diagonal of the padded image at its indexed scale. Possible explanations include fragmented prints, step mismatches and calibration errors. These rows remain in the evaluation. The model also underestimated toe spread by 1.64 mm on average. Before relying on these estimates, review the flagged pairs and validate on separate animals.

This research prototype predicts three inputs to SFI analysis. It leaves the final index calculation and scientific interpretation to the researcher.

## Explore the code

| Task | Implementation |
| --- | --- |
| Run the synthetic example | [demo.py](demo.py) |
| Locate strips, calibrate and segment prints | [sfi_preprocessing.py](sfi_preprocessing.py) |
| Match annotation records | [Excel](collect_excel_targets.py) or [Google Sheets](collect_google_sheet_targets.py) |
| Train, cross-validate and export the model | [sfi_modeling.py](sfi_modeling.py) |
| Check the split, scores and color baseline | [audit_evaluation.py](audit_evaluation.py) |
| Predict a batch of new crops | [predict_measurements.py](predict_measurements.py) |

See [setup and commands](docs/running.md) for input formats, quality checks and reproducibility details. The reported scores require the original private data. The [test suite](tests/test_pipeline.py) runs without lab data or pretrained weights.
