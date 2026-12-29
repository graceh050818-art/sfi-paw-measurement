"""Detect paired strips, isolate ink prints and calibrate crops in pixels per mm."""

import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np


KNOWN_WIDTH_MM = 75.0
MIN_TAPE_PX = 50
PAD_FRACTION = 0.18
CNN_SIZE = 224
MODEL_PPM = 4.0
MIN_PRINT_AREA_MM2 = 10
EDGE_MARGIN_MM = 5
MERGE_GAP_MM = 20
MAX_PRINT_DIM_MM = 40
LINE_NEUTRAL_TOLERANCE = 20
LINE_MIN_LENGTH_FRAC = 0.50
LINE_MAX_ANGLE_DEG = 10
LINE_CLUSTER_GAP_PX = 100
LINE_EXCLUDE_BAND_MM = 4
BG_DOWNSCALE = 0.1
BG_CLOSE_KERNEL_PX = 9
INK_CHROMA_THRESH = 6
INK_DARKNESS_THRESH = 3


def find_strip_masks(img):
    """Return the two largest tall, bright components from left to right."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    H, W = thresh.shape
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tall = [c for c in contours if cv2.boundingRect(c)[3] > 0.4 * H
            and cv2.boundingRect(c)[2] > 20]
    tall.sort(key=cv2.contourArea, reverse=True)
    if len(tall) < 2:
        return []

    two = sorted(tall[:2], key=lambda c: cv2.boundingRect(c)[0])
    masks = []
    for c in two:
        m = np.zeros((H, W), np.uint8)
        cv2.drawContours(m, [c], -1, 255, thickness=-1)
        masks.append(m)
    return masks


def measure_strip(mask, known_width_mm=KNOWN_WIDTH_MM):
    """Per-row median width of a strip mask -> ppm, plus a keystone check
    (how much wider the top of the strip is than the bottom, as a percent --
    near 0% means a flat, non-tilted shot)."""
    widths = []
    for row in mask:
        white = np.where(row == 255)[0]
        if white.size > 0:
            widths.append(white[-1] - white[0] + 1)
    if not widths:
        return None
    widths = np.array(widths, dtype=float)
    chunk = max(1, len(widths) // 7)
    median_w = float(np.median(widths))
    top_w    = float(np.median(widths[:chunk]))
    bottom_w = float(np.median(widths[-chunk:]))
    ppm = median_w / known_width_mm
    keystone = (top_w - bottom_w) / median_w * 100.0 if median_w > 0 else 0.0
    return {"ppm": ppm, "width_px": median_w, "keystone": keystone}


def estimate_local_background(bgr):
    """Estimate local paper color by closing each channel at low resolution."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, None, fx=BG_DOWNSCALE, fy=BG_DOWNSCALE,
                        interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (BG_CLOSE_KERNEL_PX, BG_CLOSE_KERNEL_PX))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def raw_ink_items(mask, ppm, strip_width_px, min_area_mm2=0.5):
    """Measure ink contours away from the strip edges before merging."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    margin_px = EDGE_MARGIN_MM * ppm
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if x < margin_px or (x + w) > strip_width_px - margin_px:
            continue
        area_mm2 = cv2.contourArea(c) / (ppm ** 2)
        if area_mm2 >= min_area_mm2:
            items.append({"box": [x, y, x + w, y + h], "area_mm2": area_mm2})
    return items


def _gap_mm(a, b, ppm):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(0, max(ax1, bx1) - min(ax2, bx2))
    dy = max(0, max(ay1, by1) - min(ay2, by2))
    return max(dx, dy) / ppm


def merge_ink_items(items, ppm, max_gap_mm=MERGE_GAP_MM, max_dim_mm=MAX_PRINT_DIM_MM):
    """Merge nearby toe and pad fragments while limiting box dimensions."""
    items = [dict(i) for i in items]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if _gap_mm(items[i]["box"], items[j]["box"], ppm) < max_gap_mm:
                    bi, bj = items[i]["box"], items[j]["box"]
                    new_box = [min(bi[0], bj[0]), min(bi[1], bj[1]),
                               max(bi[2], bj[2]), max(bi[3], bj[3])]
                    new_w_mm = (new_box[2] - new_box[0]) / ppm
                    new_h_mm = (new_box[3] - new_box[1]) / ppm
                    if new_w_mm > max_dim_mm or new_h_mm > max_dim_mm:
                        continue
                    items[i]["box"] = new_box
                    items[i]["area_mm2"] += items[j]["area_mm2"]
                    items.pop(j)
                    changed = True
                    break
            if changed:
                break
    return items


def find_cutoff_lines(strip_region_bgr, strip_mask_local, ppm):
    """Find the pen-drawn horizontal cutoff line(s) marking the valid capture
    region on this strip. Returns a sorted list of y-positions (local coords),
    one per detected line. Uses Hough line detection because it finds long,
    roughly-straight strokes and naturally ignores handwriting (which is made
    of many short strokes at varied angles), even when the pen line and the
    handwritten label happen to touch in the raw pixels."""
    paper_bool = strip_mask_local > 0
    b, g, r = cv2.split(strip_region_bgr.astype(np.int16))
    brightness = b + g + r
    dark_enough = brightness < 580
    neutral = np.abs(b - r) <= LINE_NEUTRAL_TOLERANCE

    line_pixels = (paper_bool & dark_enough & neutral).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 3))
    line_closed = cv2.morphologyEx(line_pixels, cv2.MORPH_CLOSE, kernel)

    strip_width_px = strip_mask_local.shape[1]
    min_len = int(strip_width_px * LINE_MIN_LENGTH_FRAC)
    segments = cv2.HoughLinesP(line_closed, 1, np.pi / 180, threshold=50,
                                minLineLength=min_len, maxLineGap=40)
    if segments is None:
        return []

    y_centers = []
    for seg in segments:

        vals = np.asarray(seg).reshape(-1)
        if vals.size < 4:
            continue
        x1, y1, x2, y2 = int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < LINE_MAX_ANGLE_DEG:
            y_centers.append((y1 + y2) / 2)

    if not y_centers:
        return []

    y_centers.sort()
    clusters = [[y_centers[0]]]
    for y in y_centers[1:]:
        if y - clusters[-1][-1] <= LINE_CLUSTER_GAP_PX:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    return [float(np.median(c)) for c in clusters]


def resolve_line_bounds(line_ys_local, strip_height):
    """Turn 0, 1, or 2+ detected cutoff lines into a (top_y, bottom_y) pair.
    If a line is missing, substitute the strip's own edge in its place --
    the assumption (per the researcher) is that when the camera didn't
    capture a line, it also didn't capture any prints beyond where that
    line would have been, so the image's own edge is a safe stand-in.
    Returns (top_y, bottom_y, top_is_real, bottom_is_real)."""
    if len(line_ys_local) >= 2:
        ys = sorted(line_ys_local)
        return ys[0], ys[-1], True, True
    if len(line_ys_local) == 1:
        y = line_ys_local[0]
        if y < strip_height / 2:
            return y, strip_height, True, False
        else:
            return 0, y, False, True
    return 0, strip_height, False, False


def _draw_dashed_line(img, x0, x1, y, color, dash=15, gap=10, thickness=3):
    x = x0
    while x < x1:
        x_end = min(x + dash, x1)
        cv2.line(img, (x, y), (x_end, y), color, thickness)
        x += dash + gap


def find_prints_in_strip(strip_region_bgr, strip_mask_local, ppm, y_bounds=None, line_ys_local=None):
    """Detect blue and red prints inside one strip. Returns (kept, excluded):
    both lists of dicts with box (local coords) and series ('L'/'R'); kept
    prints also have a 'step' number. If y_bounds=(top_y, bottom_y) is given,
    only prints whose vertical center falls between the two pen-drawn cutoff
    lines are kept and stepped -- anything outside is returned as excluded,
    not numbered, so Step always counts only the valid sets."""
    paper_bool = strip_mask_local > 0

    bg = estimate_local_background(strip_region_bgr)
    b, g, r = cv2.split(strip_region_bgr.astype(np.int32))
    bg_b, bg_g, bg_r = cv2.split(bg.astype(np.int32))

    cast_bias = bg_r - bg_b
    chroma = (r - b) - cast_bias
    darkness_drop = (bg_b + bg_g + bg_r) - (b + g + r)

    dark_enough = darkness_drop > INK_DARKNESS_THRESH
    blue_ink = (paper_bool & dark_enough & (chroma < -INK_CHROMA_THRESH)).astype(np.uint8) * 255
    red_ink  = (paper_bool & dark_enough & (chroma >  INK_CHROMA_THRESH)).astype(np.uint8) * 255

    if line_ys_local:
        strip_h = strip_mask_local.shape[0]
        band_px = LINE_EXCLUDE_BAND_MM * ppm
        for ly in line_ys_local:
            y_lo = max(0, int(ly - band_px))
            y_hi = min(strip_h, int(ly + band_px) + 1)
            blue_ink[y_lo:y_hi, :] = 0
            red_ink[y_lo:y_hi, :] = 0

    k = max(3, int(ppm * 4)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blue_light = cv2.morphologyEx(blue_ink, cv2.MORPH_CLOSE, kernel)
    red_light  = cv2.morphologyEx(red_ink,  cv2.MORPH_CLOSE, kernel)

    strip_width_px = strip_mask_local.shape[1]

    prints = []
    for series, mask in (("L", blue_light), ("R", red_light)):
        raw = raw_ink_items(mask, ppm, strip_width_px)
        merged = merge_ink_items(raw, ppm)
        for it in merged:
            x1, y1, x2, y2 = it["box"]
            if it["area_mm2"] >= MIN_PRINT_AREA_MM2:
                prints.append({"box": [x1, y1, x2, y2], "series": series})

    excluded = []
    if y_bounds is not None:
        top_y, bottom_y = y_bounds
        kept = []
        for p in prints:
            center_y = (p["box"][1] + p["box"][3]) / 2
            if top_y <= center_y <= bottom_y:
                kept.append(p)
            else:
                excluded.append(p)
        prints = kept

    for series in ("L", "R"):
        group = [p for p in prints if p["series"] == series]
        group.sort(key=lambda p: -p["box"][3])
        for step, p in enumerate(group, start=1):
            p["step"] = step

    return prints, excluded


def pad_box(box, img_w, img_h, frac=PAD_FRACTION):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = int(w * frac), int(h * frac)
    return [max(0, x1 - pad_x), max(0, y1 - pad_y),
            min(img_w, x2 + pad_x), min(img_h, y2 + pad_y)]


def physical_letterbox(image, source_ppm, target_ppm=MODEL_PPM,
                       size=CNN_SIZE, fill=(255, 255, 255)):
    """Resize to ``target_ppm`` and pad; never shrink again to force a fit.

    Returns ``(canvas_or_none, resized_width, resized_height)``.  ``None`` is
    deliberate: silently center-cropping an oversized detection could remove a
    toe and corrupt its target label.  Such rows remain in the index with a QC
    flag so they can be reviewed.
    """
    if image.size == 0 or source_ppm <= 0:
        return None, 0, 0
    h, w = image.shape[:2]
    scale = target_ppm / source_ppm
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if nh > size or nw > size:
        return None, nw, nh
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (nw, nh), interpolation=interpolation)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    y_off, x_off = (size - nh) // 2, (size - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas, nw, nh


def process_image(path, csv_rows, args):
    img = cv2.imread(path)
    if img is None:
        print(f"  Could not read: {path}")
        return

    base = os.path.splitext(os.path.basename(path))[0]
    masks = find_strip_masks(img)
    if len(masks) < 2:
        print(f"  {base}: could not find two strips -- skipping")
        return

    debug = img.copy()

    for trial, mask in enumerate(masks, start=1):
        measured = measure_strip(mask, args.known_width_mm)
        if measured is None:
            continue
        ppm, keystone = measured["ppm"], measured["keystone"]
        if measured["width_px"] < MIN_TAPE_PX:
            print(f"  Trial {trial}: detected strip too narrow "
                  f"({measured['width_px']:.1f}px) -- skipping, likely noise")
            continue
        print(f"  Trial {trial}: width={measured['width_px']:.1f}px  "
              f"ppm={ppm:.2f}  keystone={keystone:.1f}%")

        for y in range(0, mask.shape[0], 40):
            white = np.where(mask[y] == 255)[0]
            if white.size > 0:
                cv2.circle(debug, (int(white[0]),  y), 4, (0, 255, 0), -1)
                cv2.circle(debug, (int(white[-1]), y), 4, (0, 255, 0), -1)
        xs_lbl = np.where(mask.any(axis=0))[0]
        label = f"T{trial}  {ppm:.2f} px/mm  {keystone:.1f}% tilt"
        font = cv2.FONT_HERSHEY_SIMPLEX
        label_width = cv2.getTextSize(label, font, 1, 2)[0][0]
        scale = min(1.1, measured["width_px"] * 0.92 / label_width)
        label_x = int(xs_lbl.mean() - label_width * scale / 2)
        label_y = int(np.flatnonzero(mask.any(axis=1))[0] + 40 * scale + 4)
        cv2.putText(debug, label, (label_x, label_y), font, scale, (55, 44, 27),
                    max(1, round(2 * scale)), cv2.LINE_AA)

        xs = np.where(mask.any(axis=0))[0]
        ys = np.where(mask.any(axis=1))[0]
        x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
        strip_region = img[y0:y1, x0:x1]
        strip_mask_local = mask[y0:y1, x0:x1]

        line_ys_local = find_cutoff_lines(strip_region, strip_mask_local, ppm)
        strip_height = strip_mask_local.shape[0]
        top_y, bottom_y, top_real, bottom_real = resolve_line_bounds(line_ys_local, strip_height)
        y_bounds = (top_y, bottom_y)

        n_real = len(line_ys_local)
        if n_real < 2:
            print(f"  Trial {trial}: found {n_real}/2 pen cutoff line(s) -- "
                  f"using the image edge in place of the missing one")

        for y, is_real in ((top_y, top_real), (bottom_y, bottom_real)):
            gy = int(y) + y0
            if is_real:
                cv2.line(debug, (x0, gy), (x1, gy), (0, 165, 255), 4)
            else:
                _draw_dashed_line(debug, x0, x1, gy, (255, 0, 255), thickness=3)

        prints, excluded = find_prints_in_strip(strip_region, strip_mask_local, ppm, y_bounds, line_ys_local)
        if excluded:
            print(f"  Trial {trial}: excluding {len(excluded)} print(s) outside "
                  f"the pen-marked region")

        for p in excluded:
            lx1, ly1, lx2, ly2 = p["box"]
            gx1, gy1, gx2, gy2 = lx1 + x0, ly1 + y0, lx2 + x0, ly2 + y0
            cv2.rectangle(debug, (gx1, gy1), (gx2, gy2), (128, 128, 128), 4)
            cv2.putText(debug, "excluded", (gx1, max(gy1 - 15, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 3)

        for p in prints:
            lx1, ly1, lx2, ly2 = p["box"]
            gx1, gy1, gx2, gy2 = lx1 + x0, ly1 + y0, lx2 + x0, ly2 + y0

            px1, py1, px2, py2 = pad_box([gx1, gy1, gx2, gy2], img.shape[1], img.shape[0])
            crop_full = img[py1:py2, px1:px2]
            crop_cnn, model_w, model_h = physical_letterbox(
                crop_full, ppm, target_ppm=args.model_ppm, size=args.model_size
            )

            crop_id = f"{base}_T{trial}_{p['series']}{p['step']}"
            fname_full = f"{crop_id}_full.png"
            fname_cnn  = f"{crop_id}_cnn.png"
            if not cv2.imwrite(os.path.join(args.crops_folder, fname_full), crop_full):
                raise OSError(f"Could not write full crop for {crop_id}")
            cnn_valid = crop_cnn is not None
            if cnn_valid:
                if not cv2.imwrite(os.path.join(args.crops_folder, fname_cnn), crop_cnn):
                    raise OSError(f"Could not write model crop for {crop_id}")
            else:
                fname_cnn = ""
                print(f"  QC: {crop_id} needs {model_w}x{model_h}px at "
                      f"{args.model_ppm:g} PPM; exceeds {args.model_size}x{args.model_size}")

            csv_rows.append([
                crop_id, os.path.basename(path), ppm, round(measured["width_px"], 1),
                gx1, gy1, gx2 - gx1, gy2 - gy1,
                crop_full.shape[1], crop_full.shape[0],
                trial, p["series"], p["step"], round(keystone, 1),
                fname_full, fname_cnn, args.model_ppm, model_w, model_h,
                int(cnn_valid), "" if cnn_valid else "model_field_of_view_exceeded",
            ])

            color = (255, 0, 0) if p["series"] == "L" else (0, 0, 255)
            cv2.rectangle(debug, (gx1, gy1), (gx2, gy2), color, 2)
            cv2.putText(debug, f"{p['series']}{p['step']}", (gx1, max(gy1 - 8, 20)),
                        font, min(1.2, ppm / 6), color, 2, cv2.LINE_AA)

    overlay = os.path.join(args.annotated_folder, "ANNOTATED_" + os.path.basename(path))
    if not cv2.imwrite(overlay, debug):
        raise OSError(f"Could not write {overlay}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-folder", required=True)
    parser.add_argument("--crops-folder", default="runs/crops")
    parser.add_argument("--annotated-folder", default="runs/annotated")
    parser.add_argument("--csv-path", default="runs/dataset.csv")
    parser.add_argument("--known-width-mm", type=float, default=KNOWN_WIDTH_MM)
    parser.add_argument("--model-ppm", type=float, default=MODEL_PPM)
    parser.add_argument("--model-size", type=int, default=CNN_SIZE)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not all(math.isfinite(value) and value > 0 for value in
               (args.model_size, args.model_ppm, args.known_width_mm)):
        raise ValueError("Width, model size and scale must be positive and finite.")
    files = sorted(
        str(path) for path in Path(args.input_folder).iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not files:
        raise ValueError(f"No images found in {args.input_folder}")
    if len({Path(path).stem.casefold() for path in files}) != len(files):
        raise ValueError("Image basenames must be unique to avoid overwriting crops.")
    for folder in (args.crops_folder, args.annotated_folder, Path(args.csv_path).parent):
        Path(folder).mkdir(parents=True, exist_ok=True)

    print(f"Found {len(files)} image(s)\n")
    csv_rows = []
    for path in files:
        print(f"Processing {os.path.basename(path)} ...")
        process_image(path, csv_rows, args)

    with open(args.csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Crop Image ID", "Source Image", "PPM", "strip_width_px",
                          "x", "y", "w", "h",
                          "crop_width_px", "crop_height_px",
                          "Trial", "Series", "Step", "keystone_percent",
                          "crop_filename_full", "crop_filename_cnn",
                          "model_ppm", "model_width_px", "model_height_px",
                          "model_input_valid", "qc_reason"])
        writer.writerows(csv_rows)

    print(f"\nSaved {len(csv_rows)} print crops to: {args.crops_folder}")
    print(f"Spreadsheet saved to: {args.csv_path}")
    print(f"Annotated images saved to: {args.annotated_folder}")
    print("GREEN dots = detected tape edges (check they hug the true edges).")
    print("Colored boxes = detected prints (blue=Series L, red=Series R), labeled by step.")


if __name__ == "__main__":
    main()
