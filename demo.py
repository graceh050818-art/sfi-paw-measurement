"""Exercise strip calibration, color segmentation and cropping on synthetic prints."""

import csv
from pathlib import Path

import cv2
import numpy as np

from sfi_preprocessing import main


def synthetic_photo():
    photo = np.full((900, 760, 3), (56, 47, 35), dtype=np.uint8)
    for start in (50, 410):
        photo[20:880, start:start + 300] = (239, 246, 249)
        for line in (105, 815):
            cv2.line(photo, (start + 8, line), (start + 291, line), (65, 65, 65), 3)
        for index, center in enumerate((705, 540, 380, 210)):
            color = (173, 80, 39) if index % 2 == 0 else (63, 66, 190)
            horizontal = start + (95 if index % 2 == 0 else 205)
            cv2.ellipse(photo, (horizontal, center + 14), (18, 36), -8, 0, 360, color, -1)
            for offset, rise in [(-34, 26), (-18, 47), (0, 55), (18, 47), (34, 26)]:
                cv2.ellipse(photo, (horizontal + offset, center - rise),
                            (6, 10), offset, 0, 360, color, -1)
    return photo


def run(folder=Path("runs/demo")):
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(raw / "DEMO W1.png"), synthetic_photo()):
        raise OSError("Could not save synthetic input")
    index = folder / "dataset.csv"
    main(["--input-folder", str(raw), "--crops-folder", str(folder / "crops"),
          "--annotated-folder", str(folder / "annotated"), "--csv-path", str(index)])
    with index.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {f"DEMO W1_T{trial}_{series}{step}"
                for trial in (1, 2) for series in "LR" for step in (1, 2)}
    if len(rows) != 8 or {row["Crop Image ID"] for row in rows} != expected:
        raise RuntimeError("Expected two prints per color per strip")
    if any(float(row["PPM"]) != 4 or row["model_input_valid"] != "1" for row in rows):
        raise RuntimeError("Unexpected calibration or crop size")
    print("Verified 8 synthetic prints at 4 px/mm.")
    return rows


if __name__ == "__main__":
    run()
