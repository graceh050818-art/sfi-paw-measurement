import unittest

from collect_google_sheet_targets import (
    DEFAULT_ALIASES,
    canonical_crop_id,
    extract_labeled_cells,
    extract_tables,
    normalize,
)

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from collect_excel_targets import find_trial_columns, consolidate
from demo import run
from sfi_modeling import (
    ID_COL, TARGET_COLS, choose_group_holdout, load_training_frame, metric_summary,
)
from sfi_preprocessing import physical_letterbox


ALIASES = {key: {normalize(value) for value in values} for key, values in DEFAULT_ALIASES.items()}


class SheetParserTests(unittest.TestCase):
    def test_canonical_crop_id(self):
        self.assertEqual(canonical_crop_id("DEMO1-W7-T2-R1"), "DEMO1 W7_T2_R1")
        self.assertEqual(canonical_crop_id("demo2 w12 t1 l3"), "DEMO2 W12_T1_L3")

    def test_table_layout(self):
        grid = [
            ["Crop ID", "Paw Length (mm)", "Toe Spread", "Intermediate Toe Spread"],
            ["DEMO1 W7_T2_R1", "18.2", 14.0, "8.1 mm"],
            ["DEMO1 W7_T2_R2", 19.0, 14.5, 8.4],
        ]
        records = extract_tables(grid, ALIASES, "Book/Tab")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["Crop Image ID"], "DEMO1 W7_T2_R1")
        self.assertAlmostEqual(records[0]["Paw Length (mm)"], 18.2)

    def test_labeled_cells_layout(self):
        grid = [
            ["DEMO1 W7_T2_R1", "", "", "", "DEMO1 W7_T2_R2"],
            ["Paw Length", 18.2, "", "", "Paw Length", 19.1],
            ["Toe Spread", 14.0, "", "", "Toe Spread", 14.8],
            ["Intermediate Toe Spread", 8.1, "", "", "Intermediate Toe Spread", 8.5],
        ]
        records = extract_labeled_cells(grid, ALIASES, "Book/Tab", "Tab", id_radius=8)
        by_id = {record["Crop Image ID"]: record for record in records}
        self.assertEqual(set(by_id), {"DEMO1 W7_T2_R1", "DEMO1 W7_T2_R2"})
        self.assertAlmostEqual(by_id["DEMO1 W7_T2_R2"]["Toe Spread (mm)"], 14.8)


class PhysicalScalingTests(unittest.TestCase):
    def test_physical_scale_is_not_fit_to_square(self):
        image = np.zeros((100, 50, 3), dtype=np.uint8)
        canvas, width, height = physical_letterbox(image, source_ppm=5.0, target_ppm=4.0, size=224)
        self.assertEqual((width, height), (40, 80))
        self.assertEqual(canvas.shape, (224, 224, 3))

    def test_oversized_crop_is_rejected(self):
        image = np.zeros((300, 100, 3), dtype=np.uint8)
        canvas, _, height = physical_letterbox(image, source_ppm=5.0, target_ppm=4.0, size=224)
        self.assertIsNone(canvas)
        self.assertEqual(height, 240)


class SplitTests(unittest.TestCase):
    def test_holdout_has_no_group_overlap(self):
        rows = []
        for group, count in zip("ABCDEFGH", [10, 9, 8, 7, 6, 5, 4, 3]):
            rows.extend({"group": group} for _ in range(count))
        frame = pd.DataFrame(rows)
        train, test = choose_group_holdout(frame, "group", 0.2, 42, candidates=50)
        self.assertFalse(set(frame.iloc[train].group) & set(frame.iloc[test].group))
        self.assertLess(abs(len(test) / len(frame) - 0.2), 0.08)


class EvaluationTests(unittest.TestCase):
    def test_macro_averages_weight_targets_equally(self):
        truth = np.array([[1, 5, 1], [3, 9, 3]])
        scores = metric_summary(truth, truth + [0, 2, 1])
        self.assertAlmostEqual(scores["macro_mae_mm"], 1.0)
        self.assertAlmostEqual(scores["macro_r2"], 1 / 3)

    def test_constant_targets_have_no_r2(self):
        truth = np.ones((3, 3))
        self.assertIsNone(metric_summary(truth, truth)["macro_r2"])

    def test_duplicate_crops_and_invalid_values_are_excluded(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index, intensity in enumerate([1, 1, 2, 3, 4]):
                name = f"{index}.png"
                cv2.imwrite(str(root / name), np.full((10, 10, 3), intensity, np.uint8))
                rows.append({
                    ID_COL: f"DEMO{index} W1_T1_L1", "crop_filename_full": name,
                    "Source Image": f"DEMO{index} W1.jpg",
                    "crop_width_px": 10, "crop_height_px": 10, "PPM": 4,
                    **dict(zip(TARGET_COLS, [28, 14, 7])),
                })
            rows[2]["PPM"] = 0
            rows[3][TARGET_COLS[-1]] = 16
            index_file = root / "index.csv"
            pd.DataFrame(rows).to_csv(index_file, index=False)
            clean = load_training_frame(index_file, None, root, 4, 224, root / "qc.csv")
            self.assertEqual(clean[ID_COL].tolist(), ["DEMO4 W1_T1_L1"])
            reasons = pd.read_csv(root / "qc.csv")["qc_reason"]
            self.assertEqual(reasons.eq("exact_duplicate_image").sum(), 2)

    def test_synthetic_photograph(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            rows = run(folder)
            for row in rows:
                crop = cv2.imread(str(folder / "crops" / row["crop_filename_cnn"]))
                self.assertEqual(crop.shape, (224, 224, 3))

    def test_blank_source_cannot_bypass_grouping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = run(root)
            frame = pd.DataFrame(rows)
            frame.loc[0, "Source Image"] = ""
            frame.to_csv(root / "index.csv", index=False)
            pd.DataFrame(columns=[ID_COL, *TARGET_COLS]).to_csv(root / "labels.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Source Image"):
                load_training_frame(root / "index.csv", root / "labels.csv",
                                    root / "crops", 4, 224, root / "qc.csv")


class WorkbookTests(unittest.TestCase):
    def test_missing_header_does_not_shift_later_weeks(self):
        grid = [["ImageJ Data", "Steps", "Trial# 1", "Trial# 2", None,
                 "Trial# 2", "Trial# 1", "Trial# 2"]]
        self.assertEqual(list(find_trial_columns(grid)),
                         [(2, 1, 1), (3, 1, 2), (5, 2, 2), (6, 3, 1), (7, 3, 2)])

    def test_contradictory_annotations_fail(self):
        record = {ID_COL: "DEMO1 W1_T1_L1", "source": "first",
                  **dict(zip(TARGET_COLS, [31, 14, 6]))}
        conflict = {**record, "source": "second", TARGET_COLS[0]: 33}
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            consolidate([record, conflict])


if __name__ == "__main__":
    unittest.main()
