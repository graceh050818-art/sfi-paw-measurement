"""Collect SFI target measurements from many Google spreadsheets and tabs.

Two layouts are supported:

* ``table``: one row per print, with an ID column and three measurement headers.
* ``labeled_cells``: measurement labels sit beside/below their numeric values;
  each block has a nearby crop ID such as ``DEMO1 W7_T2_R1``.

Use ``layout: auto`` (the default) to try a table first and labeled blocks next.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ID_COL = "Crop Image ID"
TARGET_COLS = [
    "Paw Length (mm)",
    "Toe Spread (mm)",
    "Intermediate Toe Spread (mm)",
]
DEFAULT_ALIASES = {
    ID_COL: ["crop image id", "crop id", "image id", "print id", "paw id", "id"],
    "Paw Length (mm)": ["paw length", "paw length mm"],
    "Toe Spread (mm)": ["toe spread", "toe spread mm", "digit 1 to 5", "d1 to d5"],
    "Intermediate Toe Spread (mm)": [
        "intermediate toe spread", "intermediate toe spread mm",
        "digit 2 to 4", "d2 to d4", "its",
    ],
}
CROP_ID_RE = re.compile(
    r"(?P<animal>[A-Za-z]+[A-Za-z0-9]*)[\s_-]*"
    r"W(?P<week>\d+)[\s_-]*T(?P<trial>\d+)[\s_-]*"
    r"(?P<series>[LR])(?P<step>\d+)",
    re.IGNORECASE,
)


def normalize(value) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", text)


def canonical_crop_id(value) -> str | None:
    match = CROP_ID_RE.search(str(value or ""))
    if not match:
        return None
    parts = match.groupdict()
    return (
        f"{parts['animal'].upper()} W{int(parts['week'])}_"
        f"T{int(parts['trial'])}_{parts['series'].upper()}{int(parts['step'])}"
    )


def parse_number(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip().replace(",", "")
    match = re.fullmatch(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:mm)?", text, re.I)
    if not match:
        return None
    number = float(match.group(1))
    return number if math.isfinite(number) else None


def merged_aliases(config: dict) -> dict[str, set[str]]:
    aliases = {key: {normalize(v) for v in values} for key, values in DEFAULT_ALIASES.items()}
    for key, values in config.get("aliases", {}).items():
        if key not in aliases:
            raise ValueError(f"Unknown alias target: {key}")
        aliases[key].update(normalize(v) for v in values)
    return aliases


def header_kind(value, aliases: dict[str, set[str]]) -> str | None:
    cell = normalize(value)
    for kind, options in aliases.items():
        if cell in options:
            return kind
    return None


def extract_tables(grid: list[list], aliases: dict[str, set[str]], provenance: str) -> list[dict]:
    records = []
    for row_index, row in enumerate(grid):
        columns = {}
        for col_index, value in enumerate(row):
            kind = header_kind(value, aliases)
            if kind and kind not in columns:
                columns[kind] = col_index
        if not all(key in columns for key in [ID_COL, *TARGET_COLS]):
            continue
        for data_index in range(row_index + 1, len(grid)):
            data_row = grid[data_index]
            get = lambda col: data_row[col] if col < len(data_row) else ""
            crop_id = canonical_crop_id(get(columns[ID_COL]))
            values = {target: parse_number(get(columns[target])) for target in TARGET_COLS}
            if crop_id is None and all(value is None for value in values.values()):
                break
            if crop_id and all(value is not None for value in values.values()):
                records.append({
                    ID_COL: crop_id,
                    **values,
                    "source": f"{provenance}!row{data_index + 1}",
                })
        if records:
            break
    return records


def nearby_number(grid: list[list], row: int, col: int, radius: int = 3) -> tuple[float, str] | None:
    candidates = []
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    for direction_rank, (dr, dc) in enumerate(directions):
        for distance in range(1, radius + 1):
            rr, cc = row + dr * distance, col + dc * distance
            if rr < 0 or cc < 0 or rr >= len(grid) or cc >= len(grid[rr]):
                continue
            number = parse_number(grid[rr][cc])
            if number is not None:
                candidates.append((direction_rank, distance, number, f"R{rr + 1}C{cc + 1}"))
                break
    if not candidates:
        return None
    _, _, number, location = min(candidates)
    return number, location


def extract_labeled_cells(grid: list[list], aliases: dict[str, set[str]],
                          provenance: str, tab_title: str,
                          id_radius: int = 15) -> list[dict]:
    id_cells = []
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            crop_id = canonical_crop_id(value)
            if crop_id:
                id_cells.append((r, c, crop_id))
    tab_id = canonical_crop_id(tab_title)
    partials: dict[str, dict] = {}
    sources: dict[str, list[str]] = defaultdict(list)

    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            kind = header_kind(value, aliases)
            if kind not in TARGET_COLS:
                continue
            found = nearby_number(grid, r, c)
            if found is None:
                continue
            number, number_location = found
            nearby_ids = [
                (abs(r - ir) + abs(c - ic), ir, ic, crop_id)
                for ir, ic, crop_id in id_cells
                if abs(r - ir) + abs(c - ic) <= id_radius
            ]
            crop_id = min(nearby_ids)[3] if nearby_ids else tab_id
            if crop_id is None:
                continue
            record = partials.setdefault(crop_id, {ID_COL: crop_id})
            if kind in record and abs(record[kind] - number) > 1e-6:
                raise ValueError(
                    f"Conflicting {kind} values for {crop_id} in {provenance}: "
                    f"{record[kind]} versus {number}"
                )
            record[kind] = number
            sources[crop_id].append(f"{provenance}!R{r + 1}C{c + 1}->{number_location}")

    records = []
    for crop_id, record in partials.items():
        if all(target in record for target in TARGET_COLS):
            record["source"] = " | ".join(sources[crop_id])
            records.append(record)
    return records


def spreadsheet_id(value: str) -> str:
    match = re.search(r"/spreadsheets/d/([^/]+)", value)
    return match.group(1) if match else value.strip()


def build_service(args):
    scopes = ["https://www.googleapis.com/auth/spreadsheets.readonly"]
    if args.service_account:
        from google.oauth2.service_account import Credentials
        credentials = Credentials.from_service_account_file(args.service_account, scopes=scopes)
    elif args.oauth_client:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        token_path = Path(args.token_file)
        credentials = Credentials.from_authorized_user_file(token_path, scopes) if token_path.exists() else None
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
        if not credentials or not credentials.valid:
            flow = InstalledAppFlow.from_client_secrets_file(args.oauth_client, scopes)
            credentials = flow.run_local_server(port=0)
            token_path.write_text(credentials.to_json())
    else:
        import google.auth
        credentials, _ = google.auth.default(scopes=scopes)
    from googleapiclient.discovery import build
    return build("sheets", "v4", credentials=credentials, cache_discovery=False)


def read_source(service, source: dict, aliases: dict[str, set[str]]) -> list[dict]:
    sid = spreadsheet_id(source.get("spreadsheet_url", source.get("spreadsheet_id", "")))
    if not sid:
        raise ValueError("Each source needs spreadsheet_url or spreadsheet_id")
    metadata = service.spreadsheets().get(
        spreadsheetId=sid, fields="properties.title,sheets.properties.title"
    ).execute()
    book_title = metadata["properties"]["title"]
    patterns = [re.compile(pattern) for pattern in source.get("include_tabs", [".*"])]
    excludes = [re.compile(pattern) for pattern in source.get("exclude_tabs", [])]
    layout = source.get("layout", "auto")
    records = []
    for sheet in metadata.get("sheets", []):
        tab = sheet["properties"]["title"]
        if not any(pattern.search(tab) for pattern in patterns) or any(pattern.search(tab) for pattern in excludes):
            continue
        safe_tab = tab.replace("'", "''")
        response = service.spreadsheets().values().get(
            spreadsheetId=sid, range=f"'{safe_tab}'"
        ).execute()
        grid = response.get("values", [])
        provenance = f"{book_title}/{tab}"
        tab_records = []
        if layout in {"auto", "table"}:
            tab_records = extract_tables(grid, aliases, provenance)
        if not tab_records and layout in {"auto", "labeled_cells"}:
            tab_records = extract_labeled_cells(
                grid, aliases, provenance, tab,
                id_radius=int(source.get("id_radius", 15)),
            )
        records.extend(tab_records)
        print(f"{provenance}: {len(tab_records)} complete record(s)")
    return records


def consolidate(records: Iterable[dict], tolerance: float = 1e-6) -> list[dict]:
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
            "source": " | ".join(record["source"] for record in candidates),
        })
    if conflicts:
        preview = "\n".join(f"  {crop}: {a} <> {b}" for crop, a, b in conflicts[:20])
        raise ValueError(f"Conflicting duplicate measurements:\n{preview}")
    return sorted(output, key=lambda row: row[ID_COL])


def write_coverage(dataset_csv: str | None, records: list[dict], path: Path):
    collected = {record[ID_COL] for record in records}
    report = []
    if dataset_csv:
        with open(dataset_csv, newline="", encoding="utf-8-sig") as handle:
            expected = {row[ID_COL] for row in csv.DictReader(handle) if row.get(ID_COL)}
        for crop_id in sorted(expected - collected):
            report.append({ID_COL: crop_id, "status": "missing_target"})
        for crop_id in sorted(collected - expected):
            report.append({ID_COL: crop_id, "status": "target_without_crop"})
        print(f"Coverage: {len(expected & collected)}/{len(expected)} dataset crops")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[ID_COL, "status"])
        writer.writeheader()
        writer.writerows(report)


def run(args):
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    aliases = merged_aliases(config)
    service = build_service(args)
    records = []
    for source in config.get("spreadsheets", []):
        records.extend(read_source(service, source, aliases))
    records = consolidate(records)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[ID_COL, *TARGET_COLS, "source"])
        writer.writeheader()
        writer.writerows(records)
    coverage_path = output.with_name(output.stem + "_coverage.csv")
    write_coverage(args.dataset_csv, records, coverage_path)
    print(f"Saved {len(records)} target rows to {output}")
    print(f"Saved coverage report to {coverage_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-csv", default="targets.csv")
    parser.add_argument("--dataset-csv")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--service-account")
    auth.add_argument("--oauth-client")
    parser.add_argument("--token-file", default=".google_sheets_token.json")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
