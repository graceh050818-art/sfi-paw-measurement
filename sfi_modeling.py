"""Estimate three measurements from full paw-print crops with frozen EfficientNetB0."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.preprocessing import StandardScaler


TARGET_COLS = [
    "Paw Length (mm)",
    "Toe Spread (mm)",
    "Intermediate Toe Spread (mm)",
]
ID_COL = "Crop Image ID"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prefix_from_crop_id(value: str) -> str:
    """Return the first ID label token without assigning biological meaning."""
    text = str(value).strip()
    if not text:
        raise ValueError("Blank Crop Image ID")
    return text.split()[0].split("_")[0]


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    result = {}
    for i, name in enumerate(TARGET_COLS):
        errors = y_pred[:, i] - y_true[:, i]
        result[name] = {
            "mae_mm": float(mean_absolute_error(y_true[:, i], y_pred[:, i])),
            "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
            "bias_mm": float(np.mean(errors)),
            "r2": float(r2_score(y_true[:, i], y_pred[:, i])) if len(y_true) > 1 and np.ptp(y_true[:, i]) else None,
        }
    result["macro_mae_mm"] = float(np.mean([
        result[name]["mae_mm"] for name in TARGET_COLS
    ]))
    result["macro_r2"] = None
    scores = [result[name]["r2"] for name in TARGET_COLS]
    if None not in scores:
        result["macro_r2"] = float(np.mean(scores))
    return result


def choose_group_holdout(df: pd.DataFrame, group_col: str,
                         test_fraction: float, seed: int,
                         candidates: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Choose a group-disjoint split whose row fraction is close to requested."""
    groups = df[group_col].to_numpy()
    best = None
    for offset in range(candidates):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_fraction, random_state=seed + offset
        )
        train_idx, test_idx = next(splitter.split(df, groups=groups))
        score = abs(len(test_idx) / len(df) - test_fraction)
        candidate = (score, offset, train_idx, test_idx)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    return best[2], best[3]


def load_training_frame(dataset_csv: Path, targets_csv: Path | None,
                        crops_folder: Path, target_ppm: float,
                        image_size: int, qc_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_csv)
    required = {
        ID_COL, "PPM", "crop_width_px", "crop_height_px", "crop_filename_full"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset index is missing columns: {missing}")
    if df[ID_COL].isna().any():
        raise ValueError("Missing Crop Image ID in dataset index")
    if df[ID_COL].duplicated().any():
        dupes = df.loc[df[ID_COL].duplicated(False), ID_COL].tolist()[:10]
        raise ValueError(f"Duplicate crop IDs in dataset index: {dupes}")

    if targets_csv is not None:
        targets = pd.read_csv(targets_csv)
        required_targets = {ID_COL, *TARGET_COLS}
        missing_targets = sorted(required_targets - set(targets.columns))
        if missing_targets:
            raise ValueError(f"Targets CSV is missing columns: {missing_targets}")
        targets = targets[[ID_COL, *TARGET_COLS]].copy()
        if targets[ID_COL].duplicated().any():
            dupes = targets.loc[targets[ID_COL].duplicated(False), ID_COL].tolist()[:10]
            raise ValueError(f"Duplicate crop IDs in target data: {dupes}")
        df = df.merge(targets, on=ID_COL, how="left", validate="one_to_one")

    missing_targets = sorted(set(TARGET_COLS) - set(df.columns))
    if missing_targets:
        raise ValueError(
            "No targets found. Supply --targets-csv created by "
            "collect_excel_targets.py."
        )

    for col in ["PPM", "crop_width_px", "crop_height_px", *TARGET_COLS]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    df["label_prefix"] = df[ID_COL].map(prefix_from_crop_id)
    if "Source Image" not in df.columns:
        raise ValueError("Source Image is required to identify related crops")
    df["source_group"] = df["Source Image"].fillna("").astype(str).str.strip()
    if df["source_group"].eq("").any():
        raise ValueError("Source Image cannot be blank")
    df["full_path"] = df["crop_filename_full"].map(
        lambda name: str(crops_folder / str(name))
    )
    df["model_width_px"] = np.rint(
        df["crop_width_px"] * target_ppm / df["PPM"]
    )
    df["model_height_px"] = np.rint(
        df["crop_height_px"] * target_ppm / df["PPM"]
    )

    reasons = pd.Series("", index=df.index, dtype=object)
    bad_numeric = df[["PPM", "crop_width_px", "crop_height_px", *TARGET_COLS]].isna().any(axis=1)
    reasons.loc[bad_numeric] += "missing_or_nonnumeric_value;"
    nonpositive = (df[["PPM", "crop_width_px", "crop_height_px", *TARGET_COLS]] <= 0).any(axis=1)
    reasons.loc[nonpositive] += "nonpositive_value;"
    reasons.loc[(df["model_width_px"] < 1) | (df["model_height_px"] < 1)] += "subpixel_crop;"
    oversized = (df["model_width_px"] > image_size) | (df["model_height_px"] > image_size)
    reasons.loc[oversized] += "model_field_of_view_exceeded;"
    impossible_spread = df["Intermediate Toe Spread (mm)"] > df["Toe Spread (mm)"]
    reasons.loc[impossible_spread] += "intermediate_spread_exceeds_toe_spread;"
    missing_file = ~df["full_path"].map(os.path.isfile)
    reasons.loc[missing_file] += "full_crop_file_missing;"
    df["image_sha256"] = ""
    df.loc[~missing_file, "image_sha256"] = df.loc[~missing_file, "full_path"].map(sha256_file)
    duplicate_image = df["image_sha256"].ne("") & df["image_sha256"].duplicated(False)
    reasons.loc[duplicate_image] += "exact_duplicate_image;"
    df["qc_reason"] = reasons.str.rstrip(";")
    df["include_in_model"] = df["qc_reason"].eq("")

    qc_csv.parent.mkdir(parents=True, exist_ok=True)
    df.loc[~df["include_in_model"], [
        ID_COL, "label_prefix", "image_sha256", "qc_reason"
    ]].to_csv(
        qc_csv, index=False
    )
    clean = df.loc[df["include_in_model"]].copy().reset_index(drop=True)
    if clean.empty:
        raise ValueError(f"No valid rows remain; inspect {qc_csv}")
    return clean


def image_batches(tf, frame, image_size, batch_size):
    def decode_and_scale(path, height, width, original_height, original_width):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        tf.debugging.assert_equal(tf.shape(image)[:2], [original_height, original_width])
        image = tf.image.resize(image, [height, width], antialias=True)
        vertical = image_size - height
        horizontal = image_size - width
        image = tf.pad(
            image,
            [[vertical // 2, vertical - vertical // 2],
             [horizontal // 2, horizontal - horizontal // 2], [0, 0]],
            constant_values=255.0,
        )
        image.set_shape((image_size, image_size, 3))
        return image

    columns = ("model_height_px", "model_width_px", "crop_height_px", "crop_width_px")
    dataset = tf.data.Dataset.from_tensor_slices((
        frame["full_path"].tolist(),
        *(frame[column].to_numpy(dtype="int32") for column in columns),
    ))
    return dataset.map(decode_and_scale, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(1)


def create_head(tf, feature_count, learning_rate):
    model = tf.keras.Sequential([
        tf.keras.Input((feature_count,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(len(TARGET_COLS), name="standardized_measurements"),
    ], name="regression")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.Huber(),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="scaled_mae")],
    )
    return model


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, output: Path, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i, (ax, name) in enumerate(zip(axes, TARGET_COLS)):
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.65, s=22)
        low = float(min(y_true[:, i].min(), y_pred[:, i].min()))
        high = float(max(y_true[:, i].max(), y_pred[:, i].max()))
        ax.plot([low, high], [low, high], "r--", linewidth=1.5)
        ax.set(title=name, xlabel="Actual (mm)", ylabel="Predicted (mm)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(args):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = load_training_frame(
        Path(args.dataset_csv),
        Path(args.targets_csv) if args.targets_csv else None,
        Path(args.crops_folder),
        args.target_ppm,
        args.image_size,
        output / "excluded_rows_qc.csv",
    )

    print(f"Using {len(frame)} crops from {frame.source_group.nunique()} photographs.")
    group_col = None
    if args.split_strategy == "random":
        all_indices = np.arange(len(frame))
        train_idx, test_idx = train_test_split(
            all_indices, test_size=args.test_fraction,
            random_state=args.seed, shuffle=True,
        )
    else:
        group_col = "source_group" if args.split_strategy == "source" else "label_prefix"
        if frame[group_col].nunique() < 3:
            raise ValueError(f"Need at least three {group_col} groups for grouped CV and testing")
        train_idx, test_idx = choose_group_holdout(
            frame, group_col, args.test_fraction, args.seed
        )
    train_val = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)
    if group_col and set(train_val[group_col]) & set(test[group_col]):
        raise AssertionError(f"{group_col} leakage between train/validation and test")

    n_splits = min(
        args.folds,
        train_val[group_col].nunique() if group_col else len(train_val),
    )
    if n_splits < 2:
        raise ValueError("Not enough training rows/groups for cross-validation")
    if group_col:
        cross_validator = GroupKFold(n_splits=n_splits)
        split_iterator = cross_validator.split(train_val, groups=train_val[group_col])
    else:
        cross_validator = KFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        split_iterator = cross_validator.split(train_val)
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", pooling="avg",
        input_shape=(args.image_size, args.image_size, 3),
    )
    backbone.trainable = False
    print("Extracting fixed ImageNet features for cross-validation.")
    features = backbone.predict(
        image_batches(tf, train_val, args.image_size, args.batch_size), verbose=2
    )
    y_all = train_val[TARGET_COLS].to_numpy(dtype="float32")
    oof = np.full_like(y_all, np.nan)
    fold_metrics = []
    best_epochs = []

    for fold, (tr, va) in enumerate(split_iterator, start=1):
        scaler = StandardScaler().fit(y_all[tr])
        model = create_head(tf, features.shape[1], args.learning_rate)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience,
                restore_best_weights=True, min_delta=0.0,
            ),
        ]
        history = model.fit(
            features[tr], scaler.transform(y_all[tr]),
            validation_data=(features[va], scaler.transform(y_all[va])),
            epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=0,
        )
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        best_epochs.append(best_epoch)
        print(f"Fold {fold} selected epoch {best_epoch}.")
        pred_mm = scaler.inverse_transform(model(features[va], training=False).numpy())
        oof[va] = pred_mm
        summary = metric_summary(y_all[va], pred_mm)
        summary.update({
            "fold": fold,
            "best_epoch": best_epoch,
            "train_rows": int(len(tr)),
            "validation_rows": int(len(va)),
        })
        if group_col:
            summary["train_groups"] = sorted(train_val.iloc[tr][group_col].unique().tolist())
            summary["validation_groups"] = sorted(train_val.iloc[va][group_col].unique().tolist())
        fold_metrics.append(summary)
        with (output / f"fold_{fold}_history.json").open("w") as handle:
            json.dump(history.history, handle, indent=2)

    cv_metrics = metric_summary(y_all, oof)
    cv_metrics["folds"] = fold_metrics
    cv_metrics["best_epochs"] = best_epochs
    cv_title = "Random-row CV" if group_col is None else f"Grouped CV: {group_col}"
    plot_predictions(y_all, oof, output / "cv_oof_actual_vs_predicted.png", cv_title)
    oof_output = train_val[[ID_COL, "label_prefix"]].copy()
    for i, col in enumerate(TARGET_COLS):
        oof_output[f"actual_{col}"] = y_all[:, i]
        oof_output[f"predicted_{col}"] = oof[:, i]
    oof_output.to_csv(output / "cv_oof_predictions.csv", index=False)

    final_epochs = max(1, int(np.median(best_epochs)))
    final_scaler = StandardScaler().fit(y_all)
    head = create_head(tf, features.shape[1], args.learning_rate)
    head.fit(features, final_scaler.transform(y_all), epochs=final_epochs,
             batch_size=args.batch_size, verbose=0)
    inputs = tf.keras.Input((args.image_size, args.image_size, 3), name="paw_image")
    final_model = tf.keras.Model(inputs, head(backbone(inputs, training=False)))
    y_test = test[TARGET_COLS].to_numpy(dtype="float32")
    test_ds = image_batches(tf, test, args.image_size, args.batch_size)
    test_pred = final_scaler.inverse_transform(final_model.predict(test_ds, verbose=0))
    test_metrics = metric_summary(y_test, test_pred)
    baseline = np.repeat(y_all.mean(axis=0, keepdims=True), len(test), axis=0)
    baseline_metrics = metric_summary(y_test, baseline)

    final_model.save(output / "sfi_measurement_model.keras")
    joblib.dump(final_scaler, output / "target_scaler.joblib")
    metadata = {
        "seed": args.seed,
        "train_validation_rows": len(train_val),
        "test_rows": len(test),
        "train_validation_photos": int(train_val.source_group.nunique()),
        "test_photos": int(test.source_group.nunique()),
        "target_columns": TARGET_COLS,
        "target_ppm": args.target_ppm,
        "image_size": args.image_size,
        "full_crop_column": "crop_filename_full",
        "split_strategy": args.split_strategy,
        "group_column": group_col,
        "final_epochs": final_epochs,
        "train_validation_label_prefixes": sorted(train_val["label_prefix"].unique().tolist()),
        "test_label_prefixes": sorted(test["label_prefix"].unique().tolist()),
        "cv": cv_metrics,
        "test": test_metrics,
        "mean_baseline_test": baseline_metrics,
    }
    with (output / "metrics_and_metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    split_rows = frame[[ID_COL, "label_prefix"]].copy()
    test_ids = set(test[ID_COL])
    split_rows["split"] = split_rows[ID_COL].map(
        lambda value: "test" if value in test_ids else "train_validation"
    )
    split_rows.to_csv(output / "split_assignments.csv", index=False)
    test_output = test[[ID_COL, "label_prefix"]].copy()
    for i, col in enumerate(TARGET_COLS):
        test_output[f"actual_{col}"] = y_test[:, i]
        test_output[f"predicted_{col}"] = test_pred[:, i]
    test_output.to_csv(output / "test_predictions.csv", index=False)
    plot_predictions(
        y_test, test_pred, output / "test_actual_vs_predicted.png",
        "Untouched random-row test set" if group_col is None else f"Untouched grouped test set: {group_col}",
    )
    print(json.dumps({"cv": metric_summary(y_all, oof), "test": test_metrics,
                      "mean_baseline_test": baseline_metrics}, indent=2))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--targets-csv")
    parser.add_argument("--crops-folder", required=True)
    parser.add_argument("--output-dir", default="model_output")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--target-ppm", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--split-strategy", choices=["random", "source", "prefix"], default="source",
        help="random rows, source-image groups, or first-label-prefix groups",
    )
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not np.isfinite(args.target_ppm) or args.target_ppm <= 0 or args.image_size < 32:
        parser.error("Expected a positive scale and image size of at least 32.")
    return args


if __name__ == "__main__":
    run(parse_args())
