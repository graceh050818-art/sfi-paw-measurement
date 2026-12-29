"""Check the saved split, review crop geometry and benchmark a color-only predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sfi_modeling import ID_COL, TARGET_COLS, metric_summary


def audit(dataset_csv: Path, model_dir: Path):
    index = pd.read_csv(dataset_csv).set_index(ID_COL, verify_integrity=True)
    if index["Source Image"].isna().any():
        raise ValueError("Source image names are required to verify the holdout.")
    splits = pd.read_csv(model_dir / "split_assignments.csv").set_index(ID_COL, verify_integrity=True)
    reports = []
    for filename, split in [("cv_oof_predictions", "train_validation"), ("test_predictions", "test")]:
        report = pd.read_csv(model_dir / f"{filename}.csv").set_index(ID_COL, verify_integrity=True)
        expected = splits.index[splits["split"] == split]
        if set(report.index) != set(expected):
            raise ValueError(f"Prediction IDs disagree with the {split} assignment.")
        reports.append(report.join(index.loc[report.index, [
            "Source Image", "Series", "PPM", "crop_width_px", "crop_height_px",
        ]]))
    train, test = reports
    if set(train["Source Image"]) & set(test["Source Image"]):
        raise ValueError("At least one photograph occurs in both partitions.")
    complete = pd.concat(reports, verify_integrity=True)
    if not complete["Series"].isin(["L", "R"]).all():
        raise ValueError("Expected L and R ink series.")
    actual = [f"actual_{name}" for name in TARGET_COLS]
    predicted = [f"predicted_{name}" for name in TARGET_COLS]
    diagonal = np.hypot(complete["crop_width_px"], complete["crop_height_px"]) / complete["PPM"]
    flagged = complete[actual[0]] > diagonal
    complete["diagonal_mm"] = diagonal
    complete.loc[flagged].to_csv(model_dir / "geometry_review.csv")

    by_color = train.groupby("Series")[actual].mean()
    color_predictions = by_color.loc[test["Series"]].to_numpy()
    truth = test[actual].to_numpy()
    metrics = metric_summary(truth, test[predicted].to_numpy())
    saved = json.loads((model_dir / "metrics_and_metadata.json").read_text())["test"]
    for key in ["macro_mae_mm", "macro_r2"]:
        if metrics[key] is None or saved[key] is None:
            if metrics[key] != saved[key]:
                raise ValueError(f"Disagreement on {key}")
        else:
            np.testing.assert_allclose(metrics[key], saved[key], atol=1e-5)
    summary = {
        "training_photos": int(train["Source Image"].nunique()),
        "test_photos": int(test["Source Image"].nunique()),
        "shared_prefix_count": len(set(train.label_prefix) & set(test.label_prefix)),
        "geometry_flags": int(flagged.sum()),
        "test_crops": len(test),
        "cnn_test": metrics,
        "series_mean_test": metric_summary(truth, color_predictions),
    }
    result = json.dumps(summary, indent=2, allow_nan=False)
    (model_dir / "audit.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-csv", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.dataset_csv, args.model_dir)
