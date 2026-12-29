"""Predict paw length and spreads in millimetres for indexed full crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


from sfi_modeling import ID_COL, image_batches


def run(args):
    import tensorflow as tf

    model_dir = Path(args.model_dir)
    with (model_dir / "metrics_and_metadata.json").open() as handle:
        metadata = json.load(handle)
    model = tf.keras.models.load_model(model_dir / "sfi_measurement_model.keras", compile=False)
    scaler = joblib.load(model_dir / "target_scaler.joblib")
    frame = pd.read_csv(args.dataset_csv)
    required = {ID_COL, "PPM", "crop_width_px", "crop_height_px", "crop_filename_full"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset CSV is missing columns: {missing}")

    image_size = int(metadata["image_size"])
    target_ppm = float(metadata["target_ppm"])
    crops = Path(args.crops_folder)
    frame["full_path"] = frame["crop_filename_full"].map(lambda value: str(crops / str(value)))
    dimensions = ["PPM", "crop_width_px", "crop_height_px"]
    if frame.empty or frame[ID_COL].isna().any() or frame[ID_COL].duplicated().any():
        raise ValueError("Provide one unique ID per crop.")
    frame[dimensions] = frame[dimensions].apply(pd.to_numeric)
    if not np.isfinite(frame[dimensions]).all().all() or (frame[dimensions] <= 0).any().any():
        raise ValueError("Scale and dimensions must be finite and positive.")
    frame["model_width_px"] = np.rint(frame["crop_width_px"] * target_ppm / frame["PPM"]).astype(int)
    frame["model_height_px"] = np.rint(frame["crop_height_px"] * target_ppm / frame["PPM"]).astype(int)
    oversized = (frame["model_width_px"] > image_size) | (frame["model_height_px"] > image_size)
    if oversized.any():
        ids = frame.loc[oversized, ID_COL].tolist()[:10]
        raise ValueError(f"Crops exceed the trained physical field of view: {ids}")

    if (frame[["model_width_px", "model_height_px"]] < 1).any().any():
        raise ValueError("Crop smaller than one pixel at model scale.")
    ds = image_batches(tf, frame, image_size, args.batch_size)
    standardized = model.predict(ds, verbose=1)
    predicted_mm = scaler.inverse_transform(standardized)
    output = frame[[ID_COL]].copy()
    for i, name in enumerate(metadata["target_columns"]):
        output[name] = predicted_mm[:, i]
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_csv, index=False)
    print(f"Saved {len(output)} predictions to {args.output_csv}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--crops-folder", required=True)
    parser.add_argument("--output-csv", default="predicted_measurements_mm.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
