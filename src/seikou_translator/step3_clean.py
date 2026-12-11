"""Step 3: pick panels to keep, OCR dialogue, locate speech bubbles and erase their text."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw

from seikou_translator.step2_panels import _save_rgb_array, list_image_files
from seikou_translator.ui import bind_recenter, place_centered

SELECTION_FILE = "selection.json"
REVIEW_FILE = "review.json"
MANUAL_FILE = "manual_erase.json"


# --------------------------------------------------------------------------- #
# Panel selection
# --------------------------------------------------------------------------- #


def list_panels(panels_dir: Path) -> list[str]:
    """Return panel filenames in reading order (from panels.json when available)."""
    manifest_path = panels_dir / "panels.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = [p["filename"] for p in manifest.get("panels", [])]
        return [n for n in names if (panels_dir / n).exists()]
    return [p.name for p in list_image_files(panels_dir) if p.stem != "stitched"]


def load_selection(path: Path, all_panels: list[str]) -> list[str] | None:
    """Load a saved selection (kept filenames), or None if there is none."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    keep = set(data.get("keep", []))
    drop = set(data.get("drop", []))

    def kept(name: str) -> bool:
        if name in keep or name in drop:
            return name in keep
        # A panel that did not exist when the selection was saved (e.g. "panel_034b" from a
        # Step 2 split) follows the panel it was split from; brand-new panels are kept.
        stem, ext = Path(name).stem, Path(name).suffix
        parent = stem[:-1] + ext if stem[-1:].isalpha() else None
        return parent not in drop if parent else True

    return [p for p in all_panels if kept(p)]


def save_selection(path: Path, all_panels: list[str], keep: list[str]) -> None:
    keep_set = set(keep)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "keep": [p for p in all_panels if p in keep_set],
                "drop": [p for p in all_panels if p not in keep_set],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _draw_tick(img: Image.Image) -> Image.Image:
    """Overlay a big green check mark (selected panels in the picker)."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    r = max(18, min(w, h) // 5)
    cx, cy = w // 2, h // 2
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(34, 170, 60), outline=(255, 255, 255), width=3)
    pts = [(cx - r * 0.5, cy + r * 0.02), (cx - r * 0.12, cy + r * 0.4), (cx + r * 0.55, cy - r * 0.35)]
    draw.line(pts, fill=(255, 255, 255), width=max(4, r // 4), joint="curve")
    return img


def select_panels_gui(
    panels_dir: Path,
    panels: list[str],
    initial_keep: list[str] | None = None,
    thumb_width: int = 170,
    thumb_max_height: int = 340,
    columns: int = 6,
) -> list[str] | None:
    """Show a thumbnail grid; click toggles keep/drop, Shift+click applies to a range.

    Returns the kept filenames, or None if the window was closed without confirming.
    """
    import tkinter as tk
    from PIL import ImageEnhance, ImageOps, ImageTk

    # Ticked = panel will be processed. Nothing is ticked until the user picks (or a saved selection).
    keep = {p: (initial_keep is not None and p in initial_keep) for p in panels}

    root = tk.Tk()
    root.title("Step 3 - select panels to erase text from")
    root.configure(bg="#222")
    root.geometry("1180x860")

    header = tk.Label(
        root,
        text="Click = select/unselect (green tick = erase text in this panel)   |   Shift+click = apply to range   |   Enter = continue   |   Esc = cancel",
        bg="#222",
        fg="#ddd",
        font=("Segoe UI", 10),
    )
    header.pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(body, bg="#222", highlightthickness=0)
    scrollbar = tk.Scrollbar(body, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    grid = tk.Frame(canvas, bg="#222")
    canvas.create_window((0, 0), window=grid, anchor="nw")
    grid.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))

    def on_wheel(event: Any) -> None:
        canvas.yview_scroll(int(-event.delta / 120) * 3, "units")

    root.bind_all("<MouseWheel>", on_wheel)

    photos: dict[str, tuple[Any, Any]] = {}
    cells: dict[str, tuple[tk.Label, tk.Label]] = {}
    last_clicked: dict[str, int | None] = {"idx": None}
    status = tk.Label(root, bg="#222", fg="#ddd", font=("Segoe UI", 10))

    def refresh(name: str) -> None:
        img_label, text_label = cells[name]
        on = keep[name]
        img_label.configure(image=photos[name][0 if on else 1], bg="#2c2" if on else "#555")
        text_label.configure(fg="#6f6" if on else "#999")

    def update_status() -> None:
        kept = sum(keep.values())
        status.configure(text=f"Selected {kept} / {len(panels)} panels")

    def on_click(idx: int, shift: bool) -> None:
        name = panels[idx]
        new_state = not keep[name]
        if shift and last_clicked["idx"] is not None:
            lo, hi = sorted((last_clicked["idx"], idx))
            for i in range(lo, hi + 1):
                keep[panels[i]] = new_state
                refresh(panels[i])
        else:
            keep[name] = new_state
            refresh(name)
        last_clicked["idx"] = idx
        update_status()

    for idx, name in enumerate(panels):
        with Image.open(panels_dir / name) as img:
            img = img.convert("RGB")
            w, h = img.size
            thumb = ImageOps.contain(img, (thumb_width, thumb_max_height))
        dim = ImageEnhance.Brightness(thumb).enhance(0.45)
        thumb = _draw_tick(thumb)
        photos[name] = (ImageTk.PhotoImage(thumb), ImageTk.PhotoImage(dim))

        cell = tk.Frame(grid, bg="#222")
        cell.grid(row=idx // columns, column=idx % columns, padx=6, pady=6, sticky="n")
        img_label = tk.Label(cell, bd=0, padx=3, pady=3, cursor="hand2")
        img_label.pack()
        text_label = tk.Label(cell, text=f"{name}  ({w}x{h})", bg="#222", font=("Segoe UI", 9))
        text_label.pack()
        cells[name] = (img_label, text_label)
        for widget in (img_label, text_label):
            widget.bind("<Button-1>", lambda e, i=idx: on_click(i, bool(e.state & 0x0001)))
        refresh(name)

    result: dict[str, list[str] | None] = {"keep": None}

    def set_all(state: bool) -> None:
        for name in panels:
            keep[name] = state
            refresh(name)
        update_status()

    def confirm(_event: Any = None) -> None:
        result["keep"] = [p for p in panels if keep[p]]
        root.destroy()

    footer = tk.Frame(root, bg="#222")
    footer.pack(side="bottom", fill="x", pady=6)
    tk.Button(footer, text="Select all", command=lambda: set_all(True)).pack(side="left", padx=6)
    tk.Button(footer, text="Clear all", command=lambda: set_all(False)).pack(side="left", padx=6)
    tk.Button(footer, text="Continue (Enter)", command=confirm).pack(side="right", padx=6)
    status.pack(in_=footer, side="right", padx=12)
    update_status()

    root.bind("<Return>", confirm)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.after(50, root.focus_force)
    root.mainloop()
    return result["keep"]


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #


@dataclass
class TextLine:
    text: str
    score: float
    polygon: list[list[int]]  # 4 points [x, y]

    @property
    def rect(self) -> tuple[int, int, int, int]:
        pts = np.asarray(self.polygon)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)


OcrFn = Callable[[np.ndarray], list[TextLine]]


def make_rapidocr_fn() -> OcrFn:
    """Create an OCR function backed by RapidOCR (PaddleOCR models on onnxruntime)."""
    import logging

    from rapidocr import RapidOCR

    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    engine = RapidOCR()

    def _ocr(image_rgb: np.ndarray) -> list[TextLine]:
        result = engine(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if result.boxes is None:
            return []
        lines: list[TextLine] = []
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            polygon = [[int(round(x)), int(round(y))] for x, y in box]
            lines.append(TextLine(text=str(text), score=float(score), polygon=polygon))
        return lines

    return _ocr


# --------------------------------------------------------------------------- #
# Bubble detection & cleaning
# --------------------------------------------------------------------------- #


@dataclass
class Bubble:
    kind: str  # "bubble" | "box" | "sfx" | "text"
    lines: list[TextLine]
    mask: np.ndarray | None = None  # filled region to repaint (bubble/box only)
    fill_color: tuple[int, int, int] | None = None
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    polygon: list[list[int]] = field(default_factory=list)
    id: str = ""
    erase: bool = False

    @property
    def vertical(self) -> bool:
        rects = [ln.rect for ln in self.lines]
        return all((y1 - y0) > 1.5 * (x1 - x0) for x0, y0, x1, y1 in rects) and any(
            len(ln.text) > 1 for ln in self.lines
        )

    @property
    def ordered_lines(self) -> list[TextLine]:
        if self.vertical:  # Chinese vertical columns: right -> left
            return sorted(self.lines, key=lambda ln: -ln.rect[0])
        return sorted(self.lines, key=lambda ln: (ln.rect[1], ln.rect[0]))

    @property
    def text(self) -> str:
        return "".join(ln.text for ln in self.ordered_lines)

    @property
    def text_bbox(self) -> tuple[int, int, int, int]:
        rects = np.asarray([ln.rect for ln in self.lines])
        x0, y0 = rects[:, 0].min(), rects[:, 1].min()
        x1, y1 = rects[:, 2].max(), rects[:, 3].max()
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def _has_cjk(text: str) -> bool:
    return any("㐀" <= ch <= "鿿" or "豈" <= ch <= "﫿" for ch in text)


WATERMARK_CHARS = set("腾讯动漫")


def _on_bubble_paper(image_rgb: np.ndarray, rect: tuple[int, int, int, int], ring: int = 8) -> bool:
    """True if the text sits on flat bright 'paper' (a bubble), not on artwork."""
    h, w = image_rgb.shape[:2]
    x0, y0, x1, y1 = rect
    ox0, oy0, ox1, oy1 = max(0, x0 - ring), max(0, y0 - ring), min(w, x1 + ring), min(h, y1 + ring)
    outer = np.zeros((h, w), dtype=bool)
    outer[oy0:oy1, ox0:ox1] = True
    outer[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = False
    px = image_rgb[outer]
    if px.size == 0:
        return False
    gray = px.astype(np.float32).mean(axis=1)
    return float(np.median(gray)) >= 215 and float(np.mean(gray >= 200)) >= 0.8


def rescue_missed_lines(
    image_rgb: np.ndarray,
    lines: list[TextLine],
    ocr_fn: OcrFn,
    bright_threshold: int = 200,
    min_area_ratio: float = 0.003,
    max_area_ratio: float = 0.5,
    min_score: float = 0.6,
    max_glyph: int = 80,
) -> list[TextLine]:
    """Second OCR pass on bubbles the whole-panel OCR found no text in.

    Very short lines (e.g. "哦?" alone in a big bubble) are often missed on the full
    panel but read fine when the bubble is cropped (and enlarged if small). Only flat,
    bright regions (real bubbles, not glows) without any detected text are retried.
    """
    h, w = image_rgb.shape[:2]
    labels, stats = _bright_components(image_rgb, bright_threshold)
    centers = []
    known_rects = []
    for line in lines:
        if not _is_noise(line, min_score):
            x0, y0, x1, y1 = line.rect
            centers.append(((x0 + x1) / 2, (y0 + y1) / 2))
            known_rects.append((x0, y0, x1, y1))

    def overlaps_known(r: tuple[int, int, int, int]) -> bool:
        area = max(1, (r[2] - r[0]) * (r[3] - r[1]))
        for k in known_rects:
            ix = max(0, min(r[2], k[2]) - max(r[0], k[0]))
            iy = max(0, min(r[3], k[3]) - max(r[1], k[1]))
            if ix * iy >= 0.5 * area:
                return True
        return False
    extra: list[TextLine] = []
    for label in range(1, len(stats)):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        if not (min_area_ratio * w * h <= area <= max_area_ratio * w * h) or bw >= w * 0.98:
            continue
        if any(x <= cx <= x + bw and y <= cy <= y + bh for cx, cy in centers):
            continue  # already has text
        pixels = image_rgb[labels == label]
        if float(np.median(pixels)) < 215 or float(pixels.astype(np.float32).std(axis=0).mean()) > 14:
            continue  # gradient / highlight in the artwork, not a bubble
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = image_rgb[y0:y1, x0:x1]
        scale = 2.0 if min(crop.shape[:2]) < 300 else 1.0
        if scale != 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for line in ocr_fn(crop):
            mapped = TextLine(
                text=line.text,
                score=line.score,
                polygon=[[int(round(px / scale)) + x0, int(round(py / scale)) + y0] for px, py in line.polygon],
            )
            mx0, my0, mx1, my1 = mapped.rect
            cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
            inside = x <= cx <= x + bw and y <= cy <= y + bh
            duplicate = overlaps_known(mapped.rect)
            # Dialogue lettering is small; a "glyph" hundreds of px tall is OCR reading a
            # white shape in the artwork as one big character.
            glyph_ok = min(mx1 - mx0, my1 - my0) <= max_glyph
            if (
                inside and not duplicate and glyph_ok and not _is_noise(mapped, min_score)
                and _on_bubble_paper(image_rgb, mapped.rect)
            ):
                extra.append(mapped)
                known_rects.append(mapped.rect)
    return extra


def _is_noise(line: TextLine, min_score: float) -> bool:
    """Drop OCR garbage: low score, or short non-Chinese strings that aren't punctuation."""
    text = line.text.strip()
    if not text or line.score < min_score:
        return True
    if len(text) >= 2 and all(ch in WATERMARK_CHARS for ch in text):
        return True  # the site watermark (腾讯动漫), not dialogue
    if _has_cjk(text):
        return False
    if all(ch in "?!？！…·.。，,~～-—" for ch in text):
        return False  # "?!" style reactions are real dialogue
    return line.score < 0.9 or len(text) <= 2


def _cluster_lines(lines: list[TextLine]) -> list[list[TextLine]]:
    """Group lines whose rects nearly touch (same paragraph); separate paragraphs split apart."""
    n = len(lines)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rects = [ln.rect for ln in lines]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rects[i], rects[j]
            pad = 0.6 * min(min(a[2] - a[0], a[3] - a[1]), min(b[2] - b[0], b[3] - b[1]))
            if (
                a[0] - pad <= b[2]
                and b[0] - pad <= a[2]
                and a[1] - pad <= b[3]
                and b[1] - pad <= a[3]
            ):
                parent[find(i)] = find(j)

    groups: dict[int, list[TextLine]] = {}
    for i, line in enumerate(lines):
        groups.setdefault(find(i), []).append(line)
    return list(groups.values())


def _split_region(region: np.ndarray, groups: list[list[TextLine]]) -> list[np.ndarray]:
    """Split one bright region between several text groups (nearest-text assignment)."""
    if len(groups) == 1:
        return [region]
    dists = []
    for group in groups:
        seeds = np.full(region.shape, 255, dtype=np.uint8)
        for line in group:
            x0, y0, x1, y1 = line.rect
            seeds[max(0, y0) : y1, max(0, x0) : x1] = 0
        dists.append(cv2.distanceTransform(seeds, cv2.DIST_L2, 3))
    owner = np.argmin(np.stack(dists, axis=0), axis=0)
    return [region & (owner == i) for i in range(len(groups))]


def _bright_components(image_rgb: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    bright = (gray >= threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    return labels, stats


def estimate_text_color(
    image_rgb: np.ndarray,
    rects: list[tuple[int, int, int, int]],
    fill: tuple[int, int, int] | list[int],
    min_distance: float = 60.0,
) -> tuple[int, int, int] | None:
    """Color of the original lettering inside ``rects`` (x0, y0, x1, y1) on a bubble of ``fill``.

    Takes the pixels that differ most from the bubble color (the glyph cores, not the
    anti-aliased edges) and returns their median color, or None if there is no text.
    """
    h, w = image_rgb.shape[:2]
    fill_arr = np.asarray(fill, dtype=np.float32)
    samples = []
    for x0, y0, x1, y1 in rects:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            samples.append(image_rgb[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return None
    px = np.concatenate(samples).astype(np.float32)
    dist = np.linalg.norm(px - fill_arr, axis=1)
    px, dist = px[dist >= min_distance], dist[dist >= min_distance]
    if len(px) < 20:
        return None
    core = px[dist >= np.percentile(dist, 60)]
    color = np.median(core, axis=0)
    return (int(color[0]), int(color[1]), int(color[2]))


def _flat_region_around(
    image_rgb: np.ndarray,
    rect: tuple[int, int, int, int],
    tol: int = 18,
    ring: int = 6,
    text_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]] | None:
    """Flat single-color region that encloses a text rect (e.g. a black bubble with a colored border).

    The background color is taken from a thin ring just outside the text; the region is
    the connected area of that color touching the ring.
    """
    h, w = image_rgb.shape[:2]
    x0, y0, x1, y1 = rect
    ox0, oy0 = max(0, x0 - ring), max(0, y0 - ring)
    ox1, oy1 = min(w, x1 + ring), min(h, y1 + ring)
    outer = np.zeros((h, w), dtype=bool)
    outer[oy0:oy1, ox0:ox1] = True
    outer[max(0, y0) : y1, max(0, x0) : x1] = False
    if text_mask is not None:
        outer &= ~text_mask  # neighbouring lines of the same paragraph are not background
    ring_px = image_rgb[outer]
    if ring_px.size == 0:
        return None
    color = np.median(ring_px, axis=0)
    if float(np.abs(ring_px.astype(np.float32) - color).max(axis=1).mean()) > tol:
        return None  # the text does not sit on one flat color
    same = (np.abs(image_rgb.astype(np.int16) - color.astype(np.int16)).max(axis=2) <= tol).astype(np.uint8)
    _, labels, _, _ = cv2.connectedComponentsWithStats(same, connectivity=4)
    ring_labels = labels[outer & (same > 0)]
    if ring_labels.size == 0:
        return None
    values, counts = np.unique(ring_labels, return_counts=True)
    region = labels == int(values[np.argmax(counts)])
    return region, (int(color[0]), int(color[1]), int(color[2]))


def _region_bubbles(
    region: np.ndarray,
    color: tuple[int, int, int],
    group: list[TextLine],
) -> list[Bubble]:
    """Turn one filled region (holes from the text closed) into one bubble per paragraph."""
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(region.shape, dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    x, y, bw, bh = cv2.boundingRect(filled)
    kind = "box" if float(filled.sum()) / max(1, bw * bh) > 0.92 else "bubble"
    bubbles: list[Bubble] = []
    groups = _cluster_lines(group)
    for part, sub in zip(_split_region(filled.astype(bool), groups), groups):
        part_u8 = part.astype(np.uint8)
        part_contours, _ = cv2.findContours(part_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not part_contours:
            continue
        biggest = max(part_contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(biggest, 2.0, True).reshape(-1, 2).tolist()
        px, py, pw, ph = cv2.boundingRect(part_u8)
        bubbles.append(
            Bubble(
                kind=kind,
                lines=sub,
                mask=part,
                fill_color=color,
                bbox=(int(px), int(py), int(pw), int(ph)),
                polygon=[[int(a), int(b)] for a, b in approx],
            )
        )
    return bubbles


def _dark_bubbles(
    image_rgb: np.ndarray,
    lines: list[TextLine],
    max_bubble_ratio: float,
    min_margin: int = 10,
) -> tuple[list[Bubble], list[TextLine]]:
    """Find bubbles whose fill is not bright (black/colored bubbles) for lines left over.

    A candidate must be a flat region that surrounds the text with some margin on every
    side, stays well inside the panel and is not too big, so text drawn on artwork or
    on a page-wide background is left alone.
    """
    h, w = image_rgb.shape[:2]
    text_mask = np.zeros((h, w), dtype=bool)
    for line in lines:
        x0, y0, x1, y1 = line.rect
        text_mask[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = True
    found: list[tuple[np.ndarray, tuple[int, int, int], list[TextLine]]] = []
    rest: list[TextLine] = []
    for line in lines:
        x0, y0, x1, y1 = line.rect
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        flat = (
            _flat_region_around(image_rgb, (x0, y0, x1, y1), text_mask=text_mask)
            if x1 > x0 and y1 > y0
            else None
        )
        if flat is None:
            rest.append(line)
            continue
        region, color = flat
        ys, xs = np.nonzero(region)
        rx0, ry0, rx1, ry1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        encloses = (
            rx0 <= x0 - min_margin and ry0 <= y0 - min_margin
            and rx1 >= x1 + min_margin and ry1 >= y1 + min_margin
        )
        inside_panel = rx0 > 0 and ry0 > 0 and rx1 < w and ry1 < h
        small = region.sum() <= max_bubble_ratio * w * h
        if not (encloses and inside_panel and small):
            rest.append(line)
            continue
        for entry in found:
            if entry[0][y0:y1, x0:x1].any() or (entry[0] & region).sum() > 0.5 * min(entry[0].sum(), region.sum()):
                entry[2].append(line)
                break
        else:
            found.append((region, color, [line]))
    # Lines whose own ring failed (e.g. squeezed between other lines) but that sit inside
    # a bubble found for a neighbour belong to that bubble.
    leftover: list[TextLine] = []
    for line in rest:
        x0, y0, x1, y1 = line.rect
        cx, cy = min(w - 1, max(0, (x0 + x1) // 2)), min(h - 1, max(0, (y0 + y1) // 2))
        for region, _, group in found:
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if any(cv2.pointPolygonTest(c, (float(cx), float(cy)), False) > 0 for c in contours):
                group.append(line)
                break
        else:
            leftover.append(line)
    bubbles: list[Bubble] = []
    for region, color, group in found:
        bubbles.extend(_region_bubbles(region, color, group))
    return bubbles, leftover


def detect_bubbles(
    image_rgb: np.ndarray,
    lines: list[TextLine],
    bright_threshold: int = 200,
    min_score: float = 0.6,
    max_bubble_ratio: float = 0.5,
) -> list[Bubble]:
    """Group OCR lines into bubbles/boxes (bright regions enclosing the text) or free text."""
    h, w = image_rgb.shape[:2]
    labels, stats = _bright_components(image_rgb, bright_threshold)

    by_label: dict[int, list[TextLine]] = {}
    free: list[TextLine] = []
    for line in lines:
        if _is_noise(line, min_score):
            continue
        x0, y0, x1, y1 = line.rect
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = labels[y0:y1, x0:x1]
        bright = patch[patch > 0]
        label = 0
        if bright.size >= 0.3 * patch.size:
            values, counts = np.unique(bright, return_counts=True)
            label = int(values[np.argmax(counts)])
        if label:
            lx, ly, lw, lh, area = stats[label]
            contains = lx <= x0 + 4 and ly <= y0 + 4 and lx + lw >= x1 - 4 and ly + lh >= y1 - 4
            if contains and area <= max_bubble_ratio * w * h and lw < w * 0.98:
                by_label.setdefault(label, []).append(line)
                continue
        free.append(line)

    bubbles: list[Bubble] = []
    for label, group in by_label.items():
        component = labels == label
        pixels = image_rgb[component]
        # A real bubble/box has a flat, bright background; glows and highlights in the
        # artwork are gradients. Reject those so we never paint over the art.
        if float(np.median(pixels)) < 215 or float(pixels.astype(np.float32).std(axis=0).mean()) > 14:
            free.extend(group)
            continue
        color = tuple(int(c) for c in np.median(pixels, axis=0))
        bubbles.extend(_region_bubbles(component, color, group))  # type: ignore[arg-type]

    dark, free = _dark_bubbles(image_rgb, free, max_bubble_ratio)
    bubbles.extend(dark)

    for line in free:
        x0, y0, x1, y1 = line.rect
        text = line.text.strip()
        big = (y1 - y0) >= 70 or (x1 - x0) >= 70
        if len(text) <= 1 and not big:
            continue  # tiny single glyph on artwork: almost always OCR noise
        bubbles.append(
            Bubble(
                kind="sfx" if (len(text) <= 3 and big) else "text",
                lines=[line],
                bbox=(x0, y0, x1 - x0, y1 - y0),
                polygon=line.polygon,
            )
        )

    bubbles.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return bubbles


def lettering_zone(lines: list[TextLine], shape: tuple[int, int], pad_ratio: float = 0.35, min_pad: int = 7) -> np.ndarray:
    """Area covered by the text lines, grown a little so anti-aliased strokes are included."""
    zone = np.zeros(shape, dtype=np.uint8)
    heights = []
    for line in lines:
        cv2.fillPoly(zone, [np.asarray(line.polygon, dtype=np.int32)], 1)
        x0, y0, x1, y1 = line.rect
        heights.append(min(x1 - x0, y1 - y0))  # glyph size, also for vertical columns
    if not heights:
        return zone.astype(bool)
    pad = max(min_pad, int(float(np.median(heights)) * pad_ratio))
    return cv2.dilate(zone, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)).astype(bool)


def manual_mask(strokes: list[dict[str, Any]], shape: tuple[int, int]) -> np.ndarray:
    """Rasterize freehand erase strokes ({"points": [[x, y], ...], "width": px}) into a mask."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for stroke in strokes or []:
        points = np.asarray(stroke.get("points") or [], dtype=np.int32)
        if points.size == 0:
            continue
        radius = max(1, int(round(float(stroke.get("width", 18)))) // 2)
        if len(points) == 1:
            cv2.circle(mask, (int(points[0][0]), int(points[0][1])), radius, 255, -1)
            continue
        cv2.polylines(mask, [points.reshape(-1, 1, 2)], False, 255, 2 * radius, lineType=cv2.LINE_AA)
        for x, y in (points[0], points[-1]):  # round caps, like a brush
            cv2.circle(mask, (int(x), int(y)), radius, 255, -1)
    return mask


def load_manual(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load the brush strokes painted by the user (panel filename -> strokes)."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    manual: dict[str, list[dict[str, Any]]] = {}
    for name, strokes in (data or {}).items():
        cleaned = []
        for stroke in strokes or []:
            points = [[int(x), int(y)] for x, y in (stroke.get("points") or [])]
            if points:
                cleaned.append({"width": max(1, int(stroke.get("width", 18))), "points": points})
        if cleaned:
            manual[str(name)] = cleaned
    return manual


def save_manual(path: Path, results: list[PanelResult]) -> None:
    data = {r.name: r.manual for r in results if r.manual}
    if data or path.exists():
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def clean_panel(
    image_rgb: np.ndarray,
    bubbles: list[Bubble],
    manual: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Erase the regions marked ``erase``: repaint the lettering in bubbles/boxes, inpaint text on art.

    Only the area around the text lines is repainted with the bubble color, so drawings
    inside a bubble (a chibi face, a glow the bubble merges with) are left untouched.
    Extra freehand strokes (``manual``) are inpainted too.
    """
    out = image_rgb.copy()
    inpaint_mask = np.zeros(out.shape[:2], dtype=np.uint8)
    for bubble in bubbles:
        if not bubble.erase:
            continue
        if bubble.mask is not None and bubble.fill_color is not None:
            if bubble.kind == "box":
                # A narration box is a flat rectangle: repaint the whole interior so text
                # the OCR missed (e.g. a second line) is erased too. Erode slightly to
                # keep the box border.
                zone = cv2.erode(bubble.mask.astype(np.uint8), np.ones((3, 3), np.uint8))
                out[zone.astype(bool)] = bubble.fill_color
            else:
                out[bubble.mask & lettering_zone(bubble.lines, out.shape[:2])] = bubble.fill_color
        elif bubble.polygon:
            cv2.fillPoly(inpaint_mask, [np.asarray(bubble.polygon, dtype=np.int32)], 255)
    if manual:
        inpaint_mask = np.maximum(inpaint_mask, manual_mask(manual, out.shape[:2]))
    if inpaint_mask.any():
        inpaint_mask = cv2.dilate(inpaint_mask, np.ones((7, 7), np.uint8))
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        bgr = cv2.inpaint(bgr, inpaint_mask, 7, cv2.INPAINT_TELEA)
        out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


KIND_COLORS = {"bubble": (0, 200, 0), "box": (255, 140, 0), "sfx": (255, 0, 0), "text": (255, 200, 0)}


def draw_debug(image_rgb: np.ndarray, bubbles: list[Bubble]) -> np.ndarray:
    """Overlay region outlines + ids (thick = erased, thin = kept) for checking."""
    out = image_rgb.copy()
    for bubble in bubbles:
        color = KIND_COLORS.get(bubble.kind, (255, 0, 255))
        thickness = 3 if bubble.erase else 1
        cv2.polylines(out, [np.asarray(bubble.polygon, dtype=np.int32)], True, color, thickness)
        x, y, _, _ = bubble.bbox
        label = f"{bubble.id} {bubble.kind}" + ("" if bubble.erase else " (kept)")
        org = (x, max(18, y - 6))
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


# --------------------------------------------------------------------------- #
# Region review (confirm which text regions get erased)
# --------------------------------------------------------------------------- #


@dataclass
class PanelResult:
    name: str
    image: np.ndarray
    bubbles: list[Bubble]
    manual: list[dict[str, Any]] = field(default_factory=list)


def load_decisions(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): bool(v) for k, v in data.items()}


def save_decisions(path: Path, results: list[PanelResult]) -> None:
    data = {b.id: bool(b.erase) for r in results for b in r.bubbles}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def review_regions_gui(results: list[PanelResult], max_display_width: int = 760) -> bool:
    """Step through panels; click a region (or its checkbox) to toggle erase/keep.

    Red = will be erased, grey dashed = kept. The brush mode (B) paints extra areas to
    erase (a freehand stroke saved in ``manual_erase.json``), erase mode (E) removes
    strokes, select mode (V) toggles the detected regions. Returns False if cancelled.
    """
    import math
    import tkinter as tk
    from PIL import ImageTk

    pages = list(results)
    if not pages:
        return True

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1280x900")
    state: dict[str, Any] = {
        "page": 0, "preview": False, "photo": None, "ok": False, "scale": 1.0,
        "mode": "select", "brush": 18, "stroke": None, "erasing": False, "history": [],
    }

    tk.Label(
        root,
        text="Click a region = erase/keep   |   B = brush (paint extra areas), or right-drag anywhere to paint   |   "
        "E = erase strokes   |   V = select   |   Ctrl+Z = undo   |   Space = preview   |   Left/Right = panel   |   Enter = finish   |   Esc = cancel",
        bg="#222",
        fg="#ddd",
        font=("Segoe UI", 10),
    ).pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    left = tk.Frame(body, bg="#222")
    left.pack(side="left", fill="both", expand=True)
    canvas = tk.Canvas(left, bg="#111", highlightthickness=0)
    vbar = tk.Scrollbar(left, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vbar.set)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    right = tk.Frame(body, bg="#222", width=440)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    title = tk.Label(right, bg="#222", fg="#fff", font=("Segoe UI", 11, "bold"), anchor="w", justify="left")
    title.pack(side="top", fill="x", padx=8, pady=(4, 8))

    footer = tk.Frame(right, bg="#222")
    footer.pack(side="bottom", fill="x", padx=8, pady=8)
    list_frame = tk.Frame(right, bg="#222")
    list_frame.pack(side="top", fill="both", expand=True, padx=8)

    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    bind_recenter(canvas, state)

    def page() -> PanelResult:
        return pages[state["page"]]

    def toggle(bubble: Bubble) -> None:
        bubble.erase = not bubble.erase
        render(keep_scroll=True)

    def set_page_all(value: bool) -> None:
        for bubble in pages[state["page"]].bubbles:
            bubble.erase = value
        render(keep_scroll=True)

    def snapshot() -> None:
        """Remember the panel's strokes so Ctrl+Z can undo one painting/erasing gesture."""
        strokes = [{"width": s["width"], "points": [[p[0], p[1]] for p in s["points"]]} for s in page().manual]
        state["history"].append((state["page"], strokes))
        if len(state["history"]) > 200:
            state["history"].pop(0)

    def undo(_e: Any = None) -> None:
        if state.get("stroke") is not None or state.get("erasing"):
            return
        for i in range(len(state["history"]) - 1, -1, -1):
            index, strokes = state["history"][i]
            if index == state["page"]:
                state["history"].pop(i)
                page().manual = strokes
                render(keep_scroll=True)
                return

    def set_mode(mode: str) -> None:
        state["mode"] = mode
        state["preview"] = False
        state["stroke"] = None
        state["erasing"] = False
        canvas.configure(cursor={"brush": "pencil", "erase": "dotbox"}.get(mode, "arrow"))
        render(keep_scroll=True)

    def change_brush(delta: int) -> None:
        state["brush"] = max(3, min(160, state["brush"] + delta))
        render(keep_scroll=True)

    def to_image(event: Any) -> tuple[float, float]:
        return ((canvas.canvasx(event.x) - state.get("ox", 0)) / state["scale"],
                canvas.canvasy(event.y) / state["scale"])

    def bubble_at(x: float, y: float) -> Bubble | None:
        for bubble in reversed(page().bubbles):
            if len(bubble.polygon) >= 3:
                if cv2.pointPolygonTest(np.asarray(bubble.polygon, dtype=np.float32), (x, y), False) >= 0:
                    return bubble
            else:
                bx, by, bw, bh = bubble.bbox
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    return bubble
        return None

    def _segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        c1 = vx * wx + vy * wy
        if c1 <= 0:
            return math.hypot(px - ax, py - ay)
        c2 = vx * vx + vy * vy
        if c2 <= c1:
            return math.hypot(px - bx, py - by)
        t = c1 / c2
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def stroke_hit(stroke: dict[str, Any], x: float, y: float) -> bool:
        half = max(2.0, float(stroke["width"]) / 2.0) + 4.0
        points = stroke["points"]
        if len(points) == 1:
            return math.hypot(x - points[0][0], y - points[0][1]) <= half
        return any(
            _segment_distance(x, y, *points[i], *points[i + 1]) <= half for i in range(len(points) - 1)
        )

    def erase_strokes_at(x: float, y: float) -> None:
        kept = [s for s in page().manual if not stroke_hit(s, x, y)]
        if len(kept) != len(page().manual):
            page().manual = kept
            render(keep_scroll=True)

    def render(keep_scroll: bool = False) -> None:
        current = page()
        h, w = current.image.shape[:2]
        scale = min(1.0, max_display_width / w)
        state["scale"] = scale
        shown = (
            clean_panel(current.image, current.bubbles, current.manual)
            if state["preview"] else current.image
        )
        pil = Image.fromarray(shown)
        if scale < 1.0:
            pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        y_view = canvas.yview()[0] if keep_scroll else 0.0
        canvas.delete("all")
        state["photo"] = ImageTk.PhotoImage(pil)
        canvas.create_image(0, 0, image=state["photo"], anchor="nw")
        if not state["preview"]:
            for bubble in current.bubbles:
                pts = [c * scale for p in bubble.polygon for c in p]
                if len(pts) < 6:
                    continue
                if bubble.erase:
                    canvas.create_polygon(
                        pts, fill="#e33", stipple="gray50", outline="#ff4040", width=3
                    )
                else:
                    canvas.create_polygon(
                        pts, fill="#888", stipple="gray12", outline="#cccccc", width=2, dash=(6, 4)
                    )
                x, y = bubble.bbox[0] * scale, bubble.bbox[1] * scale
                canvas.create_text(
                    x + 2,
                    max(10, y - 10),
                    text=bubble.id,
                    anchor="w",
                    fill="#ff6060" if bubble.erase else "#cccccc",
                    font=("Segoe UI", 10, "bold"),
                )
            for stroke in current.manual:
                pts = [c * scale for p in stroke["points"] for c in p]
                width = max(1, int(round(float(stroke["width"]) * scale)))
                if len(pts) == 2:
                    x, y = pts
                    r = width / 2
                    canvas.create_oval(x - r, y - r, x + r, y + r, fill="#e33", outline="#ff4040")
                elif len(pts) >= 4:
                    canvas.create_line(
                        pts, fill="#ff4040", width=width, stipple="gray50",
                        capstyle="round", joinstyle="round", smooth=True,
                    )
        place_centered(canvas, state, pil.width, pil.height)
        canvas.yview_moveto(y_view)

        erase_count = sum(bool(b.erase) for b in current.bubbles)
        mode = state["mode"]
        mode_text = {
            "select": "SELECT - click a region to erase/keep it",
            "brush": f"BRUSH - drag to paint extra erase areas ({state['brush']} px)",
            "erase": "ERASE STROKES - click/drag over painted areas to remove them",
        }[mode]
        title.configure(
            text=f"Panel {state['page'] + 1}/{len(pages)}: {current.name}\n"
            f"{erase_count}/{len(current.bubbles)} regions erased"
            + (f", {len(current.manual)} brush strokes" if current.manual else "")
            + f"\n\n{mode_text}"
            + ("\n\n[PREVIEW - press Space to go back]" if state["preview"] else "")
        )
        root.title(
            f"Step 3 - confirm text to erase - panel {state['page'] + 1}/{len(pages)} "
            f"[{mode}]"
        )
        for child in list_frame.winfo_children():
            child.destroy()
        # Keep the variables alive: a Tk variable that Python garbage-collects loses its
        # value, and every box would then show unticked.
        state["check_vars"] = []
        for bubble in current.bubbles:
            var = tk.BooleanVar(master=root, value=bool(bubble.erase))
            state["check_vars"].append(var)
            text = bubble.text if len(bubble.text) <= 22 else bubble.text[:21] + "..."
            tk.Checkbutton(
                list_frame,
                text=f"{bubble.id}  [{bubble.kind}]  {text}",
                variable=var,
                command=lambda b=bubble: toggle(b),
                anchor="w",
                justify="left",
                bg="#222",
                fg="#ff8080" if bubble.erase else "#bbbbbb",
                selectcolor="#333",
                activebackground="#333",
                activeforeground="#fff",
                font=("Microsoft YaHei UI", 10),
            ).pack(side="top", fill="x", pady=1)

    def start_stroke(event: Any) -> None:
        """Begin a brush stroke at the mouse position (used by brush mode and right-drag)."""
        x, y = to_image(event)
        snapshot()
        stroke = {"width": state["brush"], "points": [[int(round(x)), int(round(y))]]}
        page().manual.append(stroke)
        state["stroke"] = stroke
        # Paint the first dot right away (the image is redrawn on release).
        r = max(1.0, float(state["brush"]) * state["scale"] / 2)
        sx, sy = x * state["scale"] + state.get("ox", 0), y * state["scale"]
        canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill="#ff4040", outline="#ff4040")

    def on_press(event: Any) -> None:
        if state["preview"]:
            return
        x, y = to_image(event)
        if state["mode"] == "brush":
            start_stroke(event)
        elif state["mode"] == "erase":
            snapshot()
            state["erasing"] = True
            erase_strokes_at(x, y)
        else:
            bubble = bubble_at(x, y)
            if bubble is not None:
                toggle(bubble)

    def on_right_press(event: Any) -> None:
        # Right-drag always paints, so the brush can be used without switching mode.
        if not state["preview"]:
            start_stroke(event)

    def on_motion(event: Any) -> None:
        if state["stroke"] is not None:
            x, y = to_image(event)
            points = state["stroke"]["points"]
            if abs(x - points[-1][0]) + abs(y - points[-1][1]) >= 1:
                points.append([int(round(x)), int(round(y))])
                scale, ox = state["scale"], state.get("ox", 0)
                canvas.create_line(
                    points[-2][0] * scale + ox, points[-2][1] * scale,
                    points[-1][0] * scale + ox, points[-1][1] * scale,
                    fill="#ff4040", width=max(1, int(round(state["brush"] * scale))),
                    stipple="gray50", capstyle="round",
                )
        elif state["erasing"]:
            erase_strokes_at(*to_image(event))

    def on_release(_event: Any) -> None:
        if state["stroke"] is not None:
            state["stroke"] = None
            render(keep_scroll=True)
        elif state["erasing"]:
            state["erasing"] = False
            render(keep_scroll=True)

    def go(delta: int) -> None:
        new = state["page"] + delta
        if 0 <= new < len(pages):
            state["page"] = new
            state["preview"] = False
            state["stroke"] = None
            state["erasing"] = False
            render()

    def toggle_preview(_e: Any = None) -> None:
        state["preview"] = not state["preview"]
        render(keep_scroll=True)

    def finish(_e: Any = None) -> None:
        state["ok"] = True
        root.destroy()

    row1 = tk.Frame(footer, bg="#222")
    row1.pack(fill="x", pady=2)
    tk.Button(row1, text="Erase all (panel)", command=lambda: set_page_all(True)).pack(side="left", padx=2)
    tk.Button(row1, text="Keep all (panel)", command=lambda: set_page_all(False)).pack(side="left", padx=2)
    tk.Button(row1, text="Preview (Space)", command=toggle_preview).pack(side="left", padx=2)
    row2 = tk.Frame(footer, bg="#222")
    row2.pack(fill="x", pady=2)
    tk.Button(row2, text="Select (V)", command=lambda: set_mode("select"), font=("Segoe UI", 8)).pack(side="left", padx=1)
    tk.Button(row2, text="Brush (B)", command=lambda: set_mode("brush"), font=("Segoe UI", 8)).pack(side="left", padx=1)
    tk.Button(row2, text="Erase (E)", command=lambda: set_mode("erase"), font=("Segoe UI", 8)).pack(side="left", padx=1)
    tk.Button(row2, text="Brush -  [", command=lambda: change_brush(-4), font=("Segoe UI", 8)).pack(side="left", padx=1)
    tk.Button(row2, text="Brush +  ]", command=lambda: change_brush(4), font=("Segoe UI", 8)).pack(side="left", padx=1)
    row3 = tk.Frame(footer, bg="#222")
    row3.pack(fill="x", pady=2)
    tk.Button(row3, text="Undo stroke (Ctrl+Z)", command=undo).pack(side="left", padx=2)
    tk.Button(row3, text="Clear strokes (panel)", command=lambda: (snapshot(), page().manual.clear(), render(keep_scroll=True))).pack(side="left", padx=2)
    row4 = tk.Frame(footer, bg="#222")
    row4.pack(fill="x", pady=2)
    tk.Button(row4, text="< Prev (Left)", command=lambda: go(-1)).pack(side="left", padx=2)
    tk.Button(row4, text="Next (Right) >", command=lambda: go(1)).pack(side="left", padx=2)
    tk.Button(row4, text="Finish (Enter)", command=finish).pack(side="right", padx=2)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<ButtonPress-3>", on_right_press)
    canvas.bind("<B3-Motion>", on_motion)
    canvas.bind("<ButtonRelease-3>", on_release)
    root.bind("<Left>", lambda _e: go(-1))
    root.bind("<Right>", lambda _e: go(1))
    root.bind("<space>", toggle_preview)
    for key in ("<b>", "<B>"):
        root.bind(key, lambda _e: set_mode("brush"))
    for key in ("<e>", "<E>"):
        root.bind(key, lambda _e: set_mode("erase"))
    for key in ("<v>", "<V>"):
        root.bind(key, lambda _e: set_mode("select"))
    root.bind("<Control-z>", undo)
    root.bind("<bracketleft>", lambda _e: change_brush(-4))
    root.bind("<bracketright>", lambda _e: change_brush(4))
    root.bind("<Return>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())
    render()
    root.after(50, root.focus_force)
    root.mainloop()
    return bool(state["ok"])


# --------------------------------------------------------------------------- #
# Chapter processing
# --------------------------------------------------------------------------- #


def detect_panels(
    panels_dir: Path,
    panels: list[str],
    ocr_fn: OcrFn,
    erase_free_text: bool = False,
    decisions: dict[str, bool] | None = None,
    log_fn: Callable[[str], None] | None = print,
) -> list[PanelResult]:
    """OCR + bubble detection for every panel; assigns ids and default erase flags."""
    results: list[PanelResult] = []
    for p_idx, name in enumerate(panels, start=1):
        with Image.open(panels_dir / name) as img:
            image = np.asarray(img.convert("RGB"), dtype=np.uint8)
        lines = ocr_fn(image)
        lines += rescue_missed_lines(image, lines, ocr_fn)
        bubbles = detect_bubbles(image, lines)
        stem = Path(name).stem
        suffix = stem.split("_")[-1]
        # "034" -> p034_bNN; a split part "034b" -> p034b_bNN (never clashes with other panels).
        num = suffix if re.fullmatch(r"\d+[a-z]?", suffix) else f"{p_idx:03d}"
        for i, bubble in enumerate(bubbles, start=1):
            bubble.id = f"p{num}_b{i:02d}"
            default = bubble.mask is not None or erase_free_text
            bubble.erase = (decisions or {}).get(bubble.id, default)
        results.append(PanelResult(name=name, image=image, bubbles=bubbles))
        if log_fn is not None:
            log_fn(f"  [{p_idx}/{len(panels)}] {name}: {len(bubbles)} text regions")
    return results


def write_results(
    results: list[PanelResult],
    panels_dir: Path,
    output_dir: Path,
    image_format: str = "png",
) -> dict[str, Any]:
    """Clean panels according to the erase flags; write images, dialogues.json, script.txt."""
    ext = image_format.lower().lstrip(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / "debug"
    debug_dir.mkdir(exist_ok=True)

    panel_entries: list[dict[str, Any]] = []
    script_lines: list[str] = []
    for p_idx, result in enumerate(results, start=1):
        stem = Path(result.name).stem
        out_name = f"{stem}.{ext}"
        _save_rgb_array(clean_panel(result.image, result.bubbles, result.manual), output_dir / out_name, ext)
        _save_rgb_array(draw_debug(result.image, result.bubbles), debug_dir / f"{stem}.jpg", "jpg")

        entries: list[dict[str, Any]] = []
        if result.bubbles:
            script_lines.append(f"# {result.name}")
        for bubble in result.bubbles:
            entries.append(
                {
                    "id": bubble.id,
                    "type": bubble.kind,
                    "text": bubble.text,
                    "translation": "",
                    "vertical": bubble.vertical,
                    "bbox": list(bubble.bbox),
                    "text_bbox": list(bubble.text_bbox),
                    "polygon": bubble.polygon,
                    "fill_color": list(bubble.fill_color) if bubble.fill_color else None,
                    "text_color": (
                        list(color)
                        if bubble.fill_color
                        and (color := estimate_text_color(
                            result.image, [ln.rect for ln in bubble.lines], bubble.fill_color
                        ))
                        else None
                    ),
                    "erased": bool(bubble.erase),
                    "lines": [
                        {"text": ln.text, "score": round(ln.score, 3), "polygon": ln.polygon}
                        for ln in bubble.ordered_lines
                    ],
                }
            )
            flag = "" if bubble.erase else " [kept]"
            script_lines.append(f"[{bubble.id}] ({bubble.kind}){flag} {bubble.text}")
        if result.bubbles:
            script_lines.append("")
        panel_entries.append(
            {
                "index": p_idx,
                "filename": out_name,
                "source": result.name,
                "size": [int(result.image.shape[1]), int(result.image.shape[0])],
                "bubbles": entries,
            }
        )

    # Remove outputs of panels that are no longer selected (from earlier runs).
    current = {Path(r.name).stem for r in results}
    for old in list(output_dir.glob("panel_*.*")) + list(debug_dir.glob("panel_*.*")):
        if old.stem not in current:
            old.unlink()

    manifest: dict[str, Any] = {"source_dir": str(panels_dir), "panels": panel_entries}
    (output_dir / "dialogues.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "script.txt").write_text("\n".join(script_lines), encoding="utf-8")
    return manifest


def process_panels(
    panels_dir: Path,
    output_dir: Path,
    keep: list[str] | None = None,
    clean_free_text: bool = False,
    ocr_fn: OcrFn | None = None,
    image_format: str = "png",
    review_fn: Callable[[list[PanelResult]], bool] | None = None,
    log_fn: Callable[[str], None] | None = print,
) -> dict[str, Any] | None:
    """Detect -> (optional review) -> clean & write. Returns None if the review was cancelled.

    Erase decisions are saved to ``review.json`` and reused as defaults on the next run.
    """
    panels = keep if keep is not None else list_panels(panels_dir)
    if ocr_fn is None:
        ocr_fn = make_rapidocr_fn()
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = output_dir / REVIEW_FILE

    results = detect_panels(
        panels_dir,
        panels,
        ocr_fn,
        erase_free_text=clean_free_text,
        decisions=load_decisions(decisions_path),
        log_fn=log_fn,
    )
    manual_path = output_dir / MANUAL_FILE
    manual = load_manual(manual_path)
    for result in results:
        result.manual = manual.get(result.name, [])
    if review_fn is not None:
        if log_fn is not None:
            log_fn("Confirm the text regions to erase in the review window...")
        if not review_fn(results):
            if log_fn is not None:
                log_fn("Review cancelled, nothing was written.")
            return None
    save_decisions(decisions_path, results)
    save_manual(manual_path, results)

    manifest = write_results(results, panels_dir, output_dir, image_format=image_format)
    total = sum(len(r.bubbles) for r in results)
    erased = sum(bool(b.erase) for r in results for b in r.bubbles)
    if log_fn is not None:
        log_fn(
            f"Step 3 complete: {len(results)} panels, {total} text regions "
            f"({erased} erased) -> {output_dir}"
        )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 3: select panels, OCR dialogue, confirm text regions and erase them."
    )
    parser.add_argument("panels_dir", type=Path, help="Step 2 output directory (panels.json + panel_*.png).")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step3')."
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="Action 1: open the panel picker (saved to step3/selection.json).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Action 2: confirm which text regions get erased (saved to step3/review.json).",
    )
    parser.add_argument(
        "--clean-sfx",
        action="store_true",
        help="Pre-mark SFX / text on artwork for erasing (inpainting). Default: keep it.",
    )
    parser.add_argument("--format", dest="image_format", choices=["png", "jpg", "webp"], default="png")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    panels_dir: Path = args.panels_dir
    output_dir: Path = args.output or panels_dir.parent / "step3"

    panels = list_panels(panels_dir)
    if not panels:
        print(f"No panels found in {panels_dir}")
        return 1

    selection_path = output_dir / SELECTION_FILE
    keep = load_selection(selection_path, panels)
    if args.select:
        print("Tick the panels to erase text from in the picker window...")
        picked = select_panels_gui(panels_dir, panels, initial_keep=keep)
        if picked is None:
            print("Panel selection cancelled.")
            return 1
        keep = picked
        save_selection(selection_path, panels, keep)
        print(f"Selected {len(keep)} / {len(panels)} panels (saved to {selection_path})")
    elif keep is not None:
        print(f"Using saved selection: {len(keep)} / {len(panels)} panels ({selection_path})")

    if keep is not None and not keep:
        print("No panels selected, nothing to do.")
        return 1

    print("Running OCR and detecting text regions...")
    manifest = process_panels(
        panels_dir=panels_dir,
        output_dir=output_dir,
        keep=keep,
        clean_free_text=args.clean_sfx,
        image_format=args.image_format,
        review_fn=review_regions_gui if args.review else None,
    )
    return 0 if manifest is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
