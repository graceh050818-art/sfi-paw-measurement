"""Extract per-print millimetre targets from downloaded SFI Excel workbooks.

The supported workbook layout has one animal per worksheet, repeated Trial 1 /
Trial 2 column pairs, and raw rows named NPL/NTS/NIT/EPL/ETS/EIT followed by
the step number. Summary, template, average, and SFI-score cells are ignored.
Only IDs present in the project dataset are written to the targets CSV.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


ID_COL = "Crop Image ID"
TARGET_COLS = [
    "Paw Length (mm)",
    "Toe Spread (mm)",
    "Intermediate Toe Spread (mm)",
]
MEASURE_TO_TARGET = {
    "PL": "Paw Length (mm)",
    "TS": "Toe Spread (mm)",
    "IT": "Intermediate Toe Spread (mm)",
}
RAW_ROW_RE = re.compile(r"^([NE])(PL|TS|IT)\s+(\d+)$", re.IGNORECASE)
TRIAL_RE = re.compile(r"^Trial\s*#?\s*([12])$", re.IGNORECASE)


def numeric(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def read_expected_ids(dataset_csv: Path) -> set[str]:
    with dataset_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if ID_COL not in (reader.fieldnames or []):
            raise ValueError(f"{dataset_csv} does not contain {ID_COL!r}")
        ids = {row[ID_COL].strip() for row in reader if row.get(ID_COL, "").strip()}
    if not ids:
        raise ValueError(f"No crop IDs found in {dataset_csv}")
    return ids


def find_raw_rows(grid):
    rows = {}
    for index, row in enumerate(grid):
        match = RAW_ROW_RE.fullmatch(str(row[1] or "").strip())
        if match:
            foot, measure, step = match.groups()
            rows[(foot.upper(), int(step), measure.upper())] = index
    return rows


def find_trial_columns(grid):
    """Yield zero-based columns with the week and trial for each measurement."""
    header = next((row for row in grid if str(row[0]).strip().lower() == "imagej data"), None)
    if header is None:
        return
    for column, value in enumerate(header[2:], start=2):
        match = TRIAL_RE.fullmatch(str(value or "").strip())
        week_index, trial_index = divmod(column - 2, 2)
        if match and int(match.group(1)) == trial_index + 1:
            yield column, week_index + 1, trial_index + 1


def extract_worksheet(ws, workbook_name: str,
                      normal_series: str, experimental_series: str) -> list[dict]:
    animal = ws.title.split(" + ")[0].strip()
    if animal.lower() in {"summary", "template"}:
        return []
    grid = list(ws.iter_rows(max_row=80, max_col=42, values_only=True))
    raw_rows = find_raw_rows(grid)
    trial_columns = list(find_trial_columns(grid))
    if not raw_rows or not trial_columns:
        return []

    mapping = {"N": normal_series, "E": experimental_series}
    records = []
    steps = sorted({step for _, step, _ in raw_rows})
    for col, week, trial in trial_columns:
        for foot in ("N", "E"):
            for step in steps:
                values = {}
                cells = []
                for measure, target in MEASURE_TO_TARGET.items():
                    row = raw_rows.get((foot, step, measure))
                    if row is None:
                        continue
                    value = numeric(grid[row][col])
                    if value is not None:
                        values[target] = value
                        cells.append(f"{get_column_letter(col + 1)}{row + 1}")
                if len(values) != len(TARGET_COLS):
                    continue
                crop_id = f"{animal} W{week}_T{trial}_{mapping[foot]}{step}"
                records.append({
                    ID_COL: crop_id,
                    **values,
                    "source": f"{workbook_name}/{ws.title}!{','.join(cells)}",
                })
    return records


def extract_workbook(path: Path, normal_series: str,
                     experimental_series: str) -> list[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    records = []
    try:
        for ws in workbook.worksheets:
            sheet_records = extract_worksheet(
                ws, path.name, normal_series, experimental_series
            )
            if sheet_records:
                print(f"{path.name}/{ws.title}: {len(sheet_records)} raw print records")
            records.extend(sheet_records)
    finally:
        workbook.close()
    return records


def consolidate(records: list[dict], tolerance: float = 1e-6) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record[ID_COL]].append(record)
    output = []
    conflicts = []
    for crop_id, candidates in grouped.items():
        first = candidates[0]
        for other in candidates[1:]:
            if any(abs(first[target] - other[target]) > tolerance for target in TARGET_COLS):
                conflicts.append((crop_id, first["source"], other["source"]))
        output.append({
            ID_COL: crop_id,
            **{target: first[target] for target in TARGET_COLS},
            "source": " | ".join(item["source"] for item in candidates),
        })
    if conflicts:
        details = "\n".join(f"  {crop_id}: {a} <> {b}" for crop_id, a, b in conflicts[:20])
        raise ValueError(f"Conflicting duplicate measurements:\n{details}")
    return sorted(output, key=lambda item: item[ID_COL])


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.normal_series == args.experimental_series:
        raise ValueError("Normal and experimental feet must map to different series")
    expected = read_expected_ids(Path(args.dataset_csv))
    workbook_paths = [Path(path).resolve() for path in args.xlsx]
    missing_files = [str(path) for path in workbook_paths if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Excel files not found: {missing_files}")

    all_records = []
    for path in workbook_paths:
        all_records.extend(extract_workbook(
            path, args.normal_series, args.experimental_series
        ))
    all_records = consolidate(all_records)
    by_id = {record[ID_COL]: record for record in all_records}
    matched_ids = expected & set(by_id)
    matched = [by_id[crop_id] for crop_id in sorted(matched_ids)]
    write_csv(Path(args.output_csv), [ID_COL, *TARGET_COLS, "source"], matched)

    coverage_rows = []
    anatomical_qc = 0
    for crop_id in sorted(expected):
        status = "missing_target"
        if crop_id in by_id:
            status = "matched"
            if by_id[crop_id]["Intermediate Toe Spread (mm)"] > by_id[crop_id]["Toe Spread (mm)"]:
                status = "matched_qc_intermediate_exceeds_toe"
                anatomical_qc += 1
        coverage_rows.append({
            ID_COL: crop_id,
            "status": status,
        })
    for crop_id in sorted(set(by_id) - expected):
        coverage_rows.append({ID_COL: crop_id, "status": "target_not_in_project_dataset"})
    coverage_path = Path(args.output_csv).with_name(Path(args.output_csv).stem + "_coverage.csv")
    write_csv(coverage_path, [ID_COL, "status"], coverage_rows)

    print(f"Extracted {len(all_records)} unique records from {len(workbook_paths)} workbook(s)")
    print(f"Matched {len(matched_ids)}/{len(expected)} project crop IDs")
    print(f"Ignored {len(set(by_id) - expected)} Excel records not present in this project")
    print(f"Flagged {anatomical_qc} matched record(s) where intermediate spread exceeds toe spread")
    print(f"Saved targets: {args.output_csv}")
    print(f"Saved coverage: {coverage_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", nargs="+", required=True, help="One or more downloaded .xlsx files")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--output-csv", default="targets.csv")
    parser.add_argument(
        "--normal-series", choices=["L", "R"], default="R",
        help="Crop series corresponding to spreadsheet rows beginning with N",
    )
    parser.add_argument(
        "--experimental-series", choices=["L", "R"], default="L",
        help="Crop series corresponding to spreadsheet rows beginning with E",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
