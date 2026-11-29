"""Step 2: Stitch raw vertical comic slices and split them into panels."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

BBox = tuple[int, int, int, int]


def natural_sort_key(path: Path) -> list[int | str]:
    """Return a sort key that orders embedded numbers numerically."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def list_image_files(input_dir: Path) -> list[Path]:
    """List supported image files in natural filename order."""
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    files = [
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise ValueError(f"No supported image files found in: {input_dir}")

    return sorted(files, key=natural_sort_key)


def stitch_images_vertically(
    image_paths: list[Path],
    target_width: int | None = None,
) -> np.ndarray:
    """Load images in order, normalize width if needed, and concatenate vertically."""
    if not image_paths:
        raise ValueError("image_paths must not be empty")

    loaded: list[Image.Image] = []
    for path in image_paths:
        with Image.open(path) as img:
            loaded.append(img.convert("RGB"))

    if target_width is None:
        widths = [img.width for img in loaded]
        target_width = Counter(widths).most_common(1)[0][0]

    arrays: list[np.ndarray] = []
    for img in loaded:
        if img.width != target_width:
            new_height = max(1, round(img.height * (target_width / img.width)))
            img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
        arrays.append(np.asarray(img, dtype=np.uint8))

    return np.concatenate(arrays, axis=0)


def _compute_uniform_rows(
    stitched: np.ndarray,
    row_std_threshold: float,
) -> np.ndarray:
    """Identify rows with nearly uniform color across width (gutter candidates)."""
    row_f = stitched.astype(np.float32)
    row_std = np.std(row_f, axis=1).max(axis=1)
    row_median = np.median(row_f, axis=1, keepdims=True)
    row_diff = np.abs(row_f - row_median)
    row_p98 = np.percentile(row_diff, 98, axis=1).max(axis=1)
    return (row_std <= row_std_threshold) & (row_p98 <= row_std_threshold * 1.5)


def _find_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open [start, end) index intervals for contiguous True runs."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def detect_gutter_panels(
    stitched: np.ndarray,
    row_std_threshold: float = 8.0,
    min_gutter_height: int = 15,
    min_panel_height: int = 80,
    padding: int = 0,
) -> list[BBox]:
    """Detect panel bounding boxes by splitting along uniform horizontal gutters."""
    height, width = stitched.shape[:2]
    is_uniform = _compute_uniform_rows(stitched, row_std_threshold)

    uniform_runs = _find_true_runs(is_uniform)
    gutter_mask = np.zeros(height, dtype=bool)
    for start, end in uniform_runs:
        is_border = start == 0 or end == height
        if is_border or (end - start) >= min_gutter_height:
            gutter_mask[start:end] = True

    content_runs = _find_true_runs(~gutter_mask)
    panels: list[BBox] = []
    for start, end in content_runs:
        while start < end and is_uniform[start]:
            start += 1
        while end > start and is_uniform[end - 1]:
            end -= 1

        if end <= start:
            continue

        y1 = max(0, start - padding)
        y2 = min(height, end + padding)
        panel_height = y2 - y1
        if panel_height >= min_panel_height:
            panels.append((0, y1, width, panel_height))

    if not panels and height > 0 and not np.all(is_uniform):
        panels.append((0, 0, width, height))

    return split_long_panels(stitched, panels, min_panel_height=min_panel_height)


def _loose_background_rows(
    crop: np.ndarray,
    color_tol: int = 12,
    dark_max: float = 30.0,
    light_min: float = 225.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per row: fraction of pixels matching the row's median color, and whether that color is black/white."""
    a = crop.astype(np.int16)
    med = np.median(a, axis=1, keepdims=True)
    frac = (np.abs(a - med).max(axis=2) <= color_tol).mean(axis=1)
    lum = med[:, 0, :].mean(axis=1)
    return frac, (lum <= dark_max) | (lum >= light_min)


def _find_loose_gutters(
    crop: np.ndarray,
    min_bg_fraction: float = 0.8,
    color_tol: int = 12,
    min_gutter_height: int = 40,
    max_gap: int = 12,
    dark_max: float = 30.0,
    light_min: float = 225.0,
) -> list[tuple[int, int]]:
    """Find black/white gutter bands that art (lightning, speed lines...) crosses.

    A row counts when most of its pixels share the row's median color and that color
    is near black or near white. Short interruptions (<= max_gap rows) are bridged.
    """
    frac, bw = _loose_background_rows(crop, color_tol, dark_max, light_min)
    mask = (frac >= min_bg_fraction) & bw
    runs = _find_true_runs(mask)
    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s >= min_gutter_height]


def _rows_blocked_by_objects(
    crop: np.ndarray,
    y_from: int,
    y_to: int,
    bg_lum: float,
    margin: int = 800,
    min_w: int = 40,
    min_h: int = 30,
    max_h: int = 700,
    min_fill: float = 0.4,
    max_edge_span: float = 0.5,
    diff_threshold: int = 40,
) -> np.ndarray:
    """Mark rows in [y_from, y_to) that a cut must not cross (speech bubbles).

    A bubble shows up as a compact, roundish region (fills most of its bounding box):
    either background color enclosed by an outline (e.g. a black bubble with a pink
    border on a black gutter), or a solid blob of the opposite extreme color (a white
    bubble on a black gutter, or vice versa). Thin strokes such as lightning are not
    compact, so cutting across them is still allowed. Bubbles are rounded, so they are
    narrow right at their top and bottom; a region with a long flat top/bottom edge is
    a piece of gutter boxed in by panel borders, not a bubble.
    """
    height = crop.shape[0]
    w0, w1 = max(0, y_from - margin), min(height, y_to + margin)
    gray = cv2.cvtColor(crop[w0:w1], cv2.COLOR_RGB2GRAY).astype(np.int16)
    win_h, win_w = gray.shape
    non_bg = (np.abs(gray - int(bg_lum)) > diff_threshold).astype(np.uint8)
    non_bg = cv2.dilate(non_bg, np.ones((3, 3), np.uint8))
    bg_dark = bg_lum < 128
    opposite = ((gray >= 225) if bg_dark else (gray <= 30)).astype(np.uint8)

    blocked = np.zeros(y_to - y_from, dtype=bool)
    for mask, enclosed_only in ((1 - non_bg, True), (opposite, False)):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, count):
            left, top, w, h, area = stats[i]
            if w < min_w or h < min_h or h > max_h or area < min_fill * w * h:
                continue
            touches = left == 0 or top == 0 or left + w == win_w or top + h == win_h
            if touches:
                continue  # open to the outside (gutter/background), or cut off by the window
            inset = max(2, h // 40)
            top_span = int(np.count_nonzero(labels[top + inset, left : left + w] == i))
            bottom_span = int(np.count_nonzero(labels[top + h - 1 - inset, left : left + w] == i))
            if max(top_span, bottom_span) > max_edge_span * w:
                continue  # flat top/bottom edge: boxed in by panel borders
            # Pad by the outline thickness so the cut also clears the bubble border.
            y0 = w0 + top - 8 - y_from
            y1 = w0 + top + h + 8 - y_from
            blocked[max(0, y0) : max(0, min(len(blocked), y1))] = True
    return blocked


def _safe_cut(
    crop: np.ndarray,
    band: tuple[int, int],
    search: int = 300,
    min_bg_fraction_outside: float = 0.5,
) -> tuple[int, int] | None:
    """Return the rows to drop between two panels near ``band``, never through a bubble.

    Prefers the largest bubble-free run inside the band; otherwise the nearest
    bubble-free, mostly-background row within ``search`` px (a zero-height cut).
    """
    start, end = band
    height = crop.shape[0]
    lo, hi = max(0, start - search), min(height, end + search)
    frac, bw = _loose_background_rows(crop[lo:hi])
    bg_lum = float(np.median(crop[start:end].reshape(-1, 3), axis=0).mean())
    blocked = _rows_blocked_by_objects(crop, lo, hi, bg_lum)

    in_band = ~blocked[start - lo : end - lo]
    runs = _find_true_runs(in_band)
    if runs:
        s, e = max(runs, key=lambda r: r[1] - r[0])
        return (int(start + s), int(start + e))

    ok = ~blocked & bw & (frac >= min_bg_fraction_outside)
    candidates = [int(lo + i) for i in np.flatnonzero(ok)]
    if not candidates:
        return None
    center = (start + end) / 2.0
    y = min(candidates, key=lambda c: abs(c - center))
    return (y, y)


def split_long_panels(
    stitched: np.ndarray,
    panels: list[BBox],
    long_factor: float = 2.2,
    min_panel_height: int = 80,
) -> list[BBox]:
    """Split panels much taller than usual along loosely-uniform black/white gutters.

    Strict gutter detection misses gutters that art crosses; the looser test is only
    applied to unusually long panels so dark scenes elsewhere are never cut. A cut
    never goes through a speech bubble: it moves next to it, or is skipped.
    """
    if len(panels) < 3:
        return panels
    median_h = float(np.median([h for _, _, _, h in panels]))
    result: list[BBox] = []
    for x, y, w, h in panels:
        if h <= long_factor * median_h:
            result.append((x, y, w, h))
            continue
        crop = stitched[y : y + h, x : x + w]
        cuts: list[tuple[int, int]] = []
        for band in _find_loose_gutters(crop):
            cut = _safe_cut(crop, band)
            if cut is None:
                continue
            s, e = cut
            if s >= min_panel_height and h - e >= min_panel_height and (not cuts or s >= cuts[-1][1]):
                cuts.append(cut)
        top = 0
        for s, e in cuts + [(h, h)]:
            if s - top >= min_panel_height:
                result.append((x, y + top, w, s - top))
            top = e
    return result


def _bubble_rows_on_art(
    crop: np.ndarray, min_area: int = 2500, min_fill: float = 0.4, pad: int = 12, max_gap: int = 80
) -> np.ndarray:
    """Rows covered by speech bubbles drawn on artwork (flat bright blobs), padded a little."""
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (5, 5))
    local_var = cv2.blur(g * g, (5, 5)) - mean * mean
    mask = ((gray >= 225) & (local_var < 120)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # bridge the lettering
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blocked = np.zeros(crop.shape[0], dtype=bool)
    for i in range(1, count):
        _, top, w, h, area = stats[i]
        if area >= min_area and area >= min_fill * w * h and w >= 60 and h >= 40:
            blocked[max(0, top - pad) : top + h + pad] = True
    # Lettering or bright art touching the border can break one bubble into several blobs;
    # never cut through the small gaps between them.
    runs = _find_true_runs(blocked)
    for (_, end), (start, _) in zip(runs, runs[1:]):
        if start - end < max_gap:
            blocked[end:start] = True
    return blocked


TextRowsFn = Callable[[np.ndarray], list[tuple[int, int]]]  # image -> [(top, bottom)] of text lines


def make_ocr_text_rows_fn() -> TextRowsFn | None:
    """Text line rows found by OCR (RapidOCR, as in Step 3), or None if it is not installed."""
    try:
        import logging

        from rapidocr import RapidOCR
    except Exception:
        return None
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    engine = RapidOCR()

    def _rows(image_rgb: np.ndarray) -> list[tuple[int, int]]:
        result = engine(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if result.boxes is None:
            return []
        return [(int(min(p[1] for p in box)), int(max(p[1] for p in box))) for box in result.boxes]

    return _rows


def _cut_costs(
    crop: np.ndarray, text_rows_fn: TextRowsFn | None = None, text_pad: int = 70
) -> tuple[np.ndarray, np.ndarray]:
    """Per row: how much detail a cut there would slice through, and whether it is off limits.

    Off limits: bubble-shaped white blobs and - when OCR is available - every text line
    plus ``text_pad`` px above/below (the bubble border around the lettering).
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    energy = np.zeros(crop.shape[0], dtype=np.float32)
    energy[1:] = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    energy = np.convolve(energy, np.ones(9) / 9, mode="same")  # a cut also spoils nearby rows
    blocked = _bubble_rows_on_art(crop)
    if text_rows_fn is not None:
        try:
            for top, bottom in text_rows_fn(crop):
                blocked[max(0, top - text_pad) : max(0, bottom + text_pad)] = True
        except Exception:
            pass  # OCR trouble: fall back to the bubble shapes alone
    return energy, blocked


def _best_row(energy: np.ndarray, blocked: np.ndarray, lo: int, hi: int, target: float, reach: float) -> int | None:
    """Calmest bubble-free row in [lo, hi), mildly preferring rows close to ``target``."""
    best: tuple[float, int] | None = None
    for y in range(max(0, lo), min(len(energy), hi)):
        if blocked[y]:
            continue
        cost = float(energy[y]) * (1.0 + 0.6 * abs(y - target) / max(1.0, reach))
        if best is None or cost < best[0]:
            best = (cost, y)
    return None if best is None else best[1]


def best_art_cut(crop: np.ndarray, min_part: int = 200, text_rows_fn: TextRowsFn | None = None) -> int | None:
    """Row to cut a panel in two across its artwork: never through a speech bubble, calm art preferred.

    Rows in the middle half are scored by how much detail they cut (vertical gradient),
    with a mild pull toward the middle; bubble rows are excluded. None if nothing is safe.
    """
    h = crop.shape[0]
    lo, hi = max(min_part, int(h * 0.25)), min(h - min_part, int(h * 0.75))
    if hi <= lo:
        return None
    energy, blocked = _cut_costs(crop, text_rows_fn)
    return _best_row(energy, blocked, lo, hi, h / 2.0, h / 2.0)


def art_cuts(
    crop: np.ndarray, parts: int, min_part: int = 200, text_rows_fn: TextRowsFn | None = None
) -> list[int]:
    """Rows that cut a panel into about ``parts`` pieces of similar height, avoiding bubbles.

    Each cut is searched around its evenly spaced position (+/- 30% of a piece); a cut
    with no bubble-free row nearby is skipped, so pieces may be fewer or uneven.
    """
    h = crop.shape[0]
    if parts < 2:
        return []
    if parts == 2:
        cut = best_art_cut(crop, min_part, text_rows_fn)
        return [cut] if cut is not None else []
    energy, blocked = _cut_costs(crop, text_rows_fn)
    piece = h / parts
    cuts: list[int] = []
    for k in range(1, parts):
        target = k * piece
        lo = max(int(target - 0.3 * piece), (cuts[-1] if cuts else 0) + min_part)
        hi = min(int(target + 0.3 * piece), h - min_part)
        if hi <= lo:
            continue
        y = _best_row(energy, blocked, lo, hi, target, 0.3 * piece)
        if y is not None:
            cuts.append(y)
    return cuts


SPLITS_FILE = "splits.json"


SplitSpec = list[int] | None | bool  # explicit cut rows, None = automatic, False = never split


def load_splits(path: Path) -> dict[str, SplitSpec]:
    """Manual splits: {panel filename: [cut rows] or None for automatic}."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, SplitSpec] = {}
    for k, v in data.items():
        if v is None or v is False:
            out[str(k)] = v
        else:
            out[str(k)] = sorted(int(r) for r in (v if isinstance(v, list) else [v]))
    return out


def parse_split_args(values: list[str]) -> dict[str, SplitSpec]:
    """'panel_034', 'panel_034:900' or 'panel_034:900,2000' (also '34') -> {filename: rows}."""
    splits: dict[str, SplitSpec] = {}
    for value in values:
        name, _, rows = value.partition(":")
        name = name.strip()
        if name.isdigit():
            name = f"panel_{int(name):03d}"
        if "." not in name:
            name += ".png"
        cut_rows = [int(r) for r in rows.replace(";", ",").split(",") if r.strip()]
        splits[name] = sorted(cut_rows) if cut_rows else None
    return splits


def _part_suffix(i: int) -> str:
    """0 -> '', 1 -> 'b', 2 -> 'c', ... (the first part keeps the original name)."""
    return "" if i == 0 else chr(ord("a") + i)


def _sort_boxes_reading_order(boxes: list[BBox], reading_order: str) -> list[BBox]:
    """Group bounding boxes into rows by vertical overlap and sort within each row."""
    if not boxes:
        return []

    sorted_by_top = sorted(boxes, key=lambda b: (b[1], b[0]))
    rows: list[list[BBox]] = []

    for box in sorted_by_top:
        _, y, _, h = box
        y_center = y + h / 2.0
        placed = False
        for row in rows:
            ref_y_min = min(b[1] for b in row)
            ref_y_max = max(b[1] + b[3] for b in row)
            overlap = min(ref_y_max, y + h) - max(ref_y_min, y)
            min_h = min(ref_y_max - ref_y_min, h)
            row_center = (ref_y_min + ref_y_max) / 2.0
            if (min_h > 0 and overlap >= 0.3 * min_h) or abs(y_center - row_center) <= 0.3 * max(min_h, 1):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    rows.sort(key=lambda row: min(b[1] for b in row))
    reverse_x = reading_order == "rtl"
    ordered: list[BBox] = []
    for row in rows:
        row.sort(key=lambda b: b[0], reverse=reverse_x)
        ordered.extend(row)
    return ordered


def detect_contour_panels(
    image: np.ndarray,
    min_area_ratio: float = 0.02,
    reading_order: str = "ltr",
) -> list[BBox]:
    """Detect bordered comic panels via Canny edge detection and external contours."""
    if reading_order not in {"ltr", "rtl"}:
        raise ValueError(f"Unsupported reading_order: {reading_order}")

    height, width = image.shape[:2]
    total_area = float(height * width)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (w * h) >= min_area_ratio * total_area:
            boxes.append((int(x), int(y), int(w), int(h)))

    if not boxes:
        return [(0, 0, width, height)]

    return _sort_boxes_reading_order(boxes, reading_order)


def _save_rgb_array(array: np.ndarray, path: Path, image_format: str) -> None:
    """Save an RGB numpy array using Pillow with explicit format handling."""
    img = Image.fromarray(array, mode="RGB")
    fmt = "JPEG" if image_format.lower() in {"jpg", "jpeg"} else image_format.upper()
    save_kwargs: dict[str, Any] = {}
    if fmt in {"JPEG", "WEBP"}:
        save_kwargs["quality"] = 95
    elif fmt == "PNG":
        save_kwargs["compress_level"] = 1  # much faster, slightly larger files
    img.save(path, format=fmt, **save_kwargs)


def process_chapter(
    input_dir: Path,
    output_dir: Path,
    mode: str = "gutter",
    min_gutter_height: int = 15,
    min_panel_height: int = 80,
    row_std_threshold: float = 8.0,
    padding: int = 0,
    reading_order: str = "ltr",
    save_stitched: bool = False,
    image_format: str = "png",
    splits: dict[str, SplitSpec] | None = None,
    text_rows_fn: TextRowsFn | None = None,
    long_factor: float = 2.2,
) -> dict[str, Any]:
    """Run Step 2 on a chapter directory: stitch images, split into panels, and write panels.json.

    Panels still taller than ``long_factor`` x the typical panel height (no gutter to cut
    at, even a loose one) are cut across the artwork automatically, never through text or
    speech bubbles. ``splits`` overrides this per panel ({filename: [rows], None = auto,
    False = keep whole}). The extra pieces are saved as ``panel_005b``, ``panel_005c``... so
    later panels keep their numbers (and the Step 3/4/5 work already done on them).
    """
    if mode not in {"gutter", "contour"}:
        raise ValueError(f"Unsupported mode: {mode}")

    ext = image_format.lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError(f"Unsupported image_format: {image_format}")

    image_paths = list_image_files(input_dir)
    stitched = stitch_images_vertically(image_paths)
    stitched_h, stitched_w = stitched.shape[:2]

    if mode == "gutter":
        bboxes = detect_gutter_panels(
            stitched,
            row_std_threshold=row_std_threshold,
            min_gutter_height=min_gutter_height,
            min_panel_height=min_panel_height,
            padding=padding,
        )
    else:
        bboxes = detect_contour_panels(
            stitched,
            reading_order=reading_order,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if save_stitched:
        _save_rgb_array(stitched, output_dir / f"stitched.{ext}", ext)

    wanted = {Path(k).stem: v for k, v in (splits or {}).items()}
    typical_h = float(np.median([b[3] for b in bboxes])) if bboxes else 0.0
    if mode == "gutter" and typical_h > 0 and len(bboxes) >= 3:
        for idx, (_, _, _, h) in enumerate(bboxes, start=1):
            stem = f"panel_{idx:03d}"
            if stem not in wanted and h > long_factor * typical_h:
                wanted[stem] = None  # too long and no gutter: cut across the artwork
    if any(v is None for v in wanted.values()) and text_rows_fn is None:
        text_rows_fn = make_ocr_text_rows_fn()  # only loaded when a panel is cut automatically
    panel_entries: list[dict[str, Any]] = []
    for idx, (x, y, w, h) in enumerate(bboxes, start=1):
        stem = f"panel_{idx:03d}"
        parts = [(stem, (x, y, w, h))]
        if stem in wanted and wanted[stem] is not False:
            rows = wanted[stem]
            if rows is None:
                n_parts = max(2, int(round(h / typical_h))) if typical_h > 0 else 2
                rows = art_cuts(stitched[y : y + h, x : x + w], n_parts, text_rows_fn=text_rows_fn)
            rows = [r for r in sorted(set(rows)) if 0 < r < h]
            if rows:
                edges = [0] + rows + [h]
                parts = [
                    (stem + _part_suffix(i), (x, y + top, w, bottom - top))
                    for i, (top, bottom) in enumerate(zip(edges, edges[1:]))
                ]
        for name, (px, py, pw, ph) in parts:
            filename = f"{name}.{ext}"
            _save_rgb_array(stitched[py : py + ph, px : px + pw], output_dir / filename, ext)
            panel_entries.append({"index": idx, "filename": filename, "bbox": [px, py, pw, ph]})
    current = {e["filename"] for e in panel_entries}
    for old in output_dir.glob(f"panel_*.{ext}"):
        if old.name not in current:
            old.unlink()  # e.g. the "b" part of a split that was removed

    manifest: dict[str, Any] = {
        "source_files": [p.name for p in image_paths],
        "stitched_size": [int(stitched_w), int(stitched_h)],
        "mode": mode,
        "panels": panel_entries,
    }
    (output_dir / "panels.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Step 2."""
    parser = argparse.ArgumentParser(
        description="Step 2: Stitch raw manhua images vertically and split into panels."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing raw chapter images.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("result/chap01/step2"),
        help="Output directory for extracted panels and panels.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["gutter", "contour"],
        default="gutter",
        help="Panel detection mode: 'gutter' (webtoon vertical scroll) or 'contour' (grid pages).",
    )
    parser.add_argument(
        "--min-gutter-height",
        type=int,
        default=15,
        help="Minimum height (px) of a uniform horizontal gap to split panels.",
    )
    parser.add_argument(
        "--min-panel-height",
        type=int,
        default=80,
        help="Minimum height (px) of a kept panel in gutter mode.",
    )
    parser.add_argument(
        "--row-std-threshold",
        type=float,
        default=8.0,
        help="Max color std deviation for a row to be treated as uniform gutter.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=0,
        help="Extra vertical padding (px) kept around each detected panel.",
    )
    parser.add_argument(
        "--reading-order",
        choices=["ltr", "rtl"],
        default="ltr",
        help="Panel ordering within rows for contour mode.",
    )
    parser.add_argument(
        "--save-stitched",
        action="store_true",
        help="Also save the full vertically stitched image.",
    )
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        metavar="PANEL[:ROW]",
        help="Cut a too-long panel across its artwork: panel_034 = automatic (pieces close to the "
        "chapter's typical panel height), or panel_034:900,2000 = cut at these rows. Cuts never go "
        "through speech bubbles. Remembered in splits.json; extra pieces are panel_034b, panel_034c...",
    )
    parser.add_argument(
        "--unsplit",
        action="append",
        default=[],
        metavar="PANEL",
        help="Keep a panel whole (undo --split, or stop the automatic split of a too-long panel).",
    )
    parser.add_argument(
        "--format",
        dest="image_format",
        choices=["png", "jpg", "webp"],
        default="png",
        help="Output image format.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Step 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    splits_path = args.output / SPLITS_FILE
    splits = load_splits(splits_path)
    splits.update(parse_split_args(args.split))
    for name in parse_split_args(args.unsplit):
        splits[name] = False  # keep whole, also against the automatic split of long panels
    if splits or splits_path.exists():
        args.output.mkdir(parents=True, exist_ok=True)
        splits_path.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = process_chapter(
        input_dir=args.input_dir,
        output_dir=args.output,
        mode=args.mode,
        min_gutter_height=args.min_gutter_height,
        min_panel_height=args.min_panel_height,
        row_std_threshold=args.row_std_threshold,
        padding=args.padding,
        reading_order=args.reading_order,
        save_stitched=args.save_stitched,
        image_format=args.image_format,
        splits=splits,
    )
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["panels"]:
        groups.setdefault(Path(entry["filename"]).stem.rstrip("bcdefghijklmnop"), []).append(entry)
    for stem, pieces in groups.items():
        if len(pieces) > 1:
            sizes = ", ".join(f"{e['filename']} ({e['bbox'][3]}px)" for e in pieces)
            print(f"  Split {stem} into {len(pieces)}: {sizes}")
    print(
        f"Stitched {len(manifest['source_files'])} images "
        f"({manifest['stitched_size'][0]}x{manifest['stitched_size'][1]}) -> "
        f"{len(manifest['panels'])} panels saved to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
