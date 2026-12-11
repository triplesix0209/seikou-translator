"""Step 6: split the very long stitched chapter at cut lines chosen by the user."""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step2_panels import _save_rgb_array
from seikou_translator.ui import bind_recenter, place_centered

CUTS_FILE = "cuts.json"
MIN_PART_HEIGHT = 20  # px - a part must be at least this tall
JPEG_MAX_HEIGHT = 60000  # safe below the 65,500 px JPEG dimension limit
WEBP_MAX_HEIGHT = 16000  # WebP images top out at 16,383 px per side


# --------------------------------------------------------------------------- #
# Chapter image & cut points
# --------------------------------------------------------------------------- #


def chapter_files(input_dir: Path) -> list[Path]:
    """The stitched chapter files written by Step 5, in order."""
    layout = input_dir / "layout.json"
    if layout.exists():
        try:
            data = json.loads(layout.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        names = [str(n) for n in data.get("chapter_files", [])]
        files = [input_dir / n for n in names if (input_dir / n).is_file()]
        if files:
            return files
    single = input_dir / "chapter.jpg"
    if single.is_file():
        return [single]
    for pattern in ("chapter_*.jpg", "chapter*.png", "chapter*.webp"):
        found = sorted(input_dir.glob(pattern))
        if found:
            return found
    return []


def load_chapter(files: list[Path]) -> np.ndarray:
    """Read the (possibly multi-file) chapter as one tall RGB image."""
    parts: list[np.ndarray] = []
    for path in files:
        with Image.open(path) as img:
            parts.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    width = max(p.shape[1] for p in parts)
    if any(p.shape[1] != width for p in parts):
        # Step 5 already normalises widths when stitching; guard against odd input anyway.
        parts = [
            p if p.shape[1] == width else cv2.resize(
                p, (width, int(round(p.shape[0] * width / p.shape[1]))), interpolation=cv2.INTER_LANCZOS4
            )
            for p in parts
        ]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def panel_files(input_dir: Path) -> list[Path]:
    """The individual Step 5 panels, in the order they were stitched."""
    layout = input_dir / "layout.json"
    if layout.exists():
        try:
            data = json.loads(layout.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        names = [str(p.get("filename")) for p in data.get("panels", []) if isinstance(p, dict) and p.get("filename")]
        files = [input_dir / n for n in names if (input_dir / n).is_file()]
        if files:
            return files
    for pattern in ("panel_*.png", "panel_*.jpg", "panel_*.webp"):
        found = sorted(input_dir.glob(pattern))
        if found:
            return found
    return []


def panel_heights(
    input_dir: Path,
    height: int,
    panels: list[Path] | None = None,
) -> list[int]:
    """Height of every Step 5 panel as it appears in the stitched chapter."""
    files = panels if panels is not None else panel_files(input_dir)
    if not files:
        return []
    sizes: list[tuple[int, int]] = []
    for path in files:
        with Image.open(path) as img:
            sizes.append(img.size)
    width = max(w for w, _ in sizes)
    heights = [int(round(h * width / w)) if w != width else int(h) for w, h in sizes]
    total = sum(heights)
    if total <= 0:
        return []
    if total != height:
        # Chapter image and panels can be from different runs; scale proportionally.
        heights = [max(1, int(round(h * height / total))) for h in heights]
        heights[-1] += height - sum(heights)
    return heights


def boundaries_from_heights(heights: list[int], height: int) -> list[int]:
    boundaries: list[int] = []
    y = 0
    for h in heights[:-1]:
        y += h
        if MIN_PART_HEIGHT <= y <= height - MIN_PART_HEIGHT:
            boundaries.append(y)
    return sorted(set(boundaries))


def panel_boundaries(
    input_dir: Path,
    height: int,
    panels: list[Path] | None = None,
) -> list[int]:
    """Rows in the stitched chapter where a new Step 5 panel begins.

    Step 5 scales every panel to the width of the widest one before stitching, so the
    same scaling is applied here; the returned rows are exactly the panel edges (the
    bottom edge of the last panel is the image height and is not returned).
    """
    return boundaries_from_heights(panel_heights(input_dir, height, panels), height)


def normalize_cuts(
    cuts: list[Any],
    height: int,
    min_part: int = MIN_PART_HEIGHT,
    boundaries: list[int] | None = None,
) -> list[int]:
    """Sorted, de-duplicated cut rows that leave a usable part above and below.

    When ``boundaries`` is given (Step 5 panel edges), each cut is snapped to the
    nearest panel boundary so parts never cut through a panel. Without boundaries,
    cuts may fall anywhere (splitting a panel into several smaller pages).
    """
    bounds = list(boundaries or [])
    rows: set[int] = set()
    for cut in cuts or []:
        try:
            value = int(round(float(cut)))
        except (TypeError, ValueError):
            continue
        if bounds:
            value = min(bounds, key=lambda b: abs(b - value))
        if min_part <= value <= height - min_part:
            rows.add(value)
    kept: list[int] = []
    for row in sorted(rows):
        if not kept or row - kept[-1] >= min_part:
            kept.append(row)
    return kept


def choose_boundaries_for_max(boundaries: list[int], height: int, max_part: int) -> list[int]:
    """Cut rows that keep every part no taller than ``max_part``.

    A panel edge is preferred when one is available within the limit; otherwise the cut
    goes through the panel exactly ``max_part`` px after the part start, so a single long
    panel is split into several smaller pages.
    """
    if max_part <= 0:
        return []
    bounds = sorted(set(boundaries))
    chosen: list[int] = []
    start = 0
    while height - start > max_part:
        candidates = [b for b in bounds if start + MIN_PART_HEIGHT <= b <= start + max_part]
        cut = max(candidates) if candidates else start + max_part
        if cut >= height or cut <= start:
            break
        chosen.append(cut)
        start = cut
    return chosen


def fit_cuts_for_limit(
    cuts: list[int],
    height: int,
    boundaries: list[int] | None = None,
    limit: int = JPEG_MAX_HEIGHT,
    min_part: int = MIN_PART_HEIGHT,
) -> list[int]:
    """Add extra cuts so every part fits the image format's height limit.

    A panel edge as close as possible to the limit is preferred; otherwise the cut is
    placed exactly ``limit`` pixels after the start of the oversized part.
    """
    if limit <= 0:
        return list(cuts)
    base = sorted({int(cut) for cut in cuts})
    bounds = sorted(set(boundaries or []))
    extra: list[int] = []
    rows = [0, *base, height]
    for y0, y1 in zip(rows, rows[1:]):
        start = y0
        while y1 - start > limit:
            target = start + limit
            candidates = [b for b in bounds if start + min_part <= b <= target]
            cut = max(candidates) if candidates else target
            if cut <= start or cut >= y1:
                break
            extra.append(cut)
            start = cut
    return sorted(set(base + extra))


def load_cuts(path: Path, height: int, boundaries: list[int] | None = None) -> list[int]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("cuts", []) if isinstance(data, dict) else data
    return normalize_cuts(rows, height, boundaries=boundaries)


def load_extra_cuts(path: Path, height: int) -> list[int]:
    """Cuts added inside panels (``extra_cuts``; older files keep them in ``cuts``)."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        rows = data.get("extra_cuts")
        if rows is None:
            rows = data.get("cuts", [])
    else:
        rows = data
    return normalize_cuts(rows, height)


def merge_cuts(
    extras: list[int],
    height: int,
    boundaries: list[int] | None = None,
    min_part: int = MIN_PART_HEIGHT,
) -> list[int]:
    """Every panel edge is a page break; extra cuts split a panel further.

    Extras too close to a panel edge are ignored (the edge already cuts there).
    """
    bounds = sorted({int(b) for b in (boundaries or [])})
    extra = [
        cut for cut in normalize_cuts(extras, height, min_part=min_part)
        if not any(abs(cut - edge) < min_part for edge in bounds)
    ]
    return sorted(set(bounds) | set(extra))


def save_cuts(
    path: Path,
    height: int,
    cuts: list[int],
    boundaries: list[int] | None = None,
    extra_cuts: list[int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"height": int(height), "cuts": [int(c) for c in cuts], "parts": len(cuts) + 1}
    if extra_cuts is not None:
        data["extra_cuts"] = [int(c) for c in extra_cuts]
    if boundaries:
        data["panel_boundaries"] = [int(b) for b in boundaries]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def split_bounds(height: int, cuts: list[int]) -> list[tuple[int, int]]:
    rows = [0, *normalize_cuts(cuts, height), height]
    return [(rows[i], rows[i + 1]) for i in range(len(rows) - 1)]


def write_parts(
    image: np.ndarray,
    output_dir: Path,
    cuts: list[int],
    image_format: str = "jpg",
) -> list[str]:
    """Write chapter.jpg (no cuts) or chapter_01.jpg, chapter_02.jpg, ... and return their names."""
    ext = image_format.lower().lstrip(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    bounds = split_bounds(image.shape[0], cuts)
    for old in output_dir.glob("chapter*.*"):
        if old.is_file():
            old.unlink()
    names: list[str] = []
    for i, (y0, y1) in enumerate(bounds, start=1):
        name = f"chapter.{ext}" if len(bounds) == 1 else f"chapter_{i:02d}.{ext}"
        _save_rgb_array(np.ascontiguousarray(image[y0:y1]), output_dir / name, ext)
        names.append(name)
    return names


# --------------------------------------------------------------------------- #
# Review window
# --------------------------------------------------------------------------- #


def review_cuts_gui(
    image: np.ndarray,
    cuts: list[int] | None = None,
    boundaries: list[int] | None = None,
    max_display_width: int = 760,
    max_display_height: int = 18000,
) -> list[int] | None:
    """Show the long chapter and choose cut rows.

    With ``boundaries`` (Step 5 panel edges) the user clicks dashed panel lines to
    toggle cuts, so a part always contains whole panels. Without boundaries the old
    free placement mode is kept. Returns the chosen rows, or None if cancelled.
    """
    import tkinter as tk
    from PIL import ImageTk

    height, width = image.shape[:2]
    boundaries = sorted(set(boundaries or []))
    boundary_mode = bool(boundaries)
    scale = min(1.0, max_display_width / width, max_display_height / height)
    display_w = max(1, int(round(width * scale)))
    display_h = max(1, int(round(height * scale)))
    display = image if scale >= 1.0 else cv2.resize(image, (display_w, display_h), interpolation=cv2.INTER_AREA)

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1180x920")
    state: dict[str, Any] = {"photo": None, "ok": False, "drag": None, "history": [], "scale": scale}
    chosen = normalize_cuts(list(cuts or []), height, boundaries=boundaries)

    tk.Label(
        root,
        text=(
            "Click a dashed panel boundary = add/remove a cut   |   Ctrl+Z = undo   |   "
            "Enter = save   |   Esc = cancel"
            if boundary_mode else
            "Click the image = add a cut line   |   drag a line = move   |   right-click a line = delete   |   "
            "Ctrl+Z = undo   |   Enter = save   |   Esc = cancel"
        ),
        bg="#222", fg="#ddd", font=("Segoe UI", 10),
    ).pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    left = tk.Frame(body, bg="#222")
    left.pack(side="left", fill="both", expand=True)
    ruler_width = 68
    ruler = tk.Canvas(left, width=ruler_width, bg="#181818", highlightthickness=0)
    ruler.pack(side="left", fill="y")
    canvas = tk.Canvas(left, bg="#111", highlightthickness=0)
    vbar = tk.Scrollbar(left, orient="vertical", command=canvas.yview)

    def sync_yview(first: str, last: str) -> None:
        vbar.set(first, last)
        ruler.yview_moveto(first)

    canvas.configure(yscrollcommand=sync_yview)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    right = tk.Frame(body, bg="#222", width=310)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    info = tk.Label(right, bg="#222", fg="#fff", anchor="nw", justify="left", font=("Segoe UI", 10), wraplength=290)
    info.pack(side="top", fill="x", padx=10, pady=(10, 6))

    tk.Label(
        right,
        text="Max part height (snapped to panels):" if boundary_mode else "Split automatically every:",
        bg="#222", fg="#ddd", font=("Segoe UI", 9), anchor="w",
    ).pack(fill="x", padx=10, pady=(8, 0))
    every_var = tk.StringVar(value="20000")
    every_row = tk.Frame(right, bg="#222")
    every_row.pack(fill="x", padx=10, pady=2)
    tk.Entry(every_row, textvariable=every_var, width=8).pack(side="left")
    tk.Label(every_row, text="px", bg="#222", fg="#ddd", font=("Segoe UI", 9)).pack(side="left", padx=(4, 8))

    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    bind_recenter(canvas, state)

    def push_history() -> None:
        state["history"].append(list(chosen))
        if len(state["history"]) > 100:
            state["history"].pop(0)

    def undo(_e: Any = None) -> None:
        if state["history"]:
            chosen[:] = state["history"].pop()
            draw_lines()

    def cutoff(y: float) -> float:
        return min(max(float(MIN_PART_HEIGHT), y), float(height - MIN_PART_HEIGHT))

    def to_image_y(event: Any) -> float:
        return canvas.canvasy(event.y) / state["scale"]

    def near_cut(y: float) -> int | None:
        tolerance = 10.0 / state["scale"]
        best, best_dist = None, tolerance
        for i, cut in enumerate(chosen):
            dist = abs(cut - y)
            if dist <= best_dist:
                best, best_dist = i, dist
        return best

    def near_boundary(y: float) -> int | None:
        tolerance = 12.0 / state["scale"]
        if not boundaries:
            return None
        best = min(boundaries, key=lambda b: abs(b - y))
        return best if abs(best - y) <= tolerance else None

    def panel_range(y0: int, y1: int) -> tuple[int, int]:
        first = 1 + sum(1 for b in boundaries if b <= y0)
        last = 1 + sum(1 for b in boundaries if b < y1)
        return first, max(first, last)

    def refresh_info() -> None:
        bounds = split_bounds(height, chosen)
        lines = [
            f"Total height: {height:,} px",
            f"Cuts: {len(chosen)}  ->  {len(bounds)} parts",
            "",
        ]
        rows: list[tuple[int | None, tuple[int, int] | None]]
        if len(bounds) <= 14:
            rows = list(enumerate(bounds, start=1))
        else:
            rows = (
                list(enumerate(bounds[:10], start=1))
                + [(None, None)]
                + list(enumerate(bounds[-3:], start=len(bounds) - 2))
            )
        for number, entry in rows:
            if entry is None:
                lines.append("...")
                continue
            y0, y1 = entry
            label = f"{number}. {y0:,} -> {y1:,} px  ({y1 - y0:,} px)"
            if boundary_mode:
                first, last = panel_range(y0, y1)
                label += f"  P{first}-{last}"
            lines.append(label)
        lines += ["", "No cuts = keep the chapter as one image."]
        if boundary_mode:
            lines.append("Dashed lines = Step 5 panel boundaries.")
        info.configure(text="\n".join(lines))

    def ruler_step() -> int:
        """Nice tick distance (image px) giving ticks roughly 80 screen px apart."""
        target = 80.0 / max(state["scale"], 0.01)
        for candidate in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000):
            if candidate >= target:
                return candidate
        return 100000

    def draw_ruler() -> None:
        ruler.configure(scrollregion=(0, 0, ruler_width, display_h))
        ruler.delete("all")
        ruler.create_line(ruler_width - 1, 0, ruler_width - 1, display_h, fill="#333")
        step = ruler_step()
        y = 0
        while y <= height:
            sy = y * state["scale"]
            ruler.create_line(ruler_width - 12, sy, ruler_width - 1, sy, fill="#777")
            if y:
                ruler.create_text(ruler_width - 15, sy, text=f"{y:,}", anchor="e",
                                  fill="#bbb", font=("Segoe UI", 7))
            y += step
        if height % step:
            sy = height * state["scale"]
            ruler.create_line(ruler_width - 12, sy, ruler_width - 1, sy, fill="#777")
            ruler.create_text(ruler_width - 15, sy, text=f"{height:,}", anchor="e",
                              fill="#bbb", font=("Segoe UI", 7))
        for boundary in boundaries:
            sy = boundary * state["scale"]
            ruler.create_line(ruler_width - 18, sy, ruler_width - 1, sy, fill="#6dbb8c", width=2)
        for cut in chosen:
            sy = cut * state["scale"]
            ruler.create_line(0, sy, ruler_width - 1, sy, fill="#ff3b3b", width=2)
        ruler.create_text(ruler_width - 4, 2, text="px", anchor="ne", fill="#888", font=("Segoe UI", 7))

    def draw_lines() -> None:
        canvas.delete("cuts")
        ox = state.get("ox", 0)
        if boundary_mode:
            for i, boundary in enumerate(boundaries):
                y = boundary * state["scale"]
                canvas.create_line(ox, y, ox + display_w, y, fill="#6dbb8c", width=1,
                                   dash=(5, 7), tags="cuts")
                if i < 80:
                    canvas.create_text(ox + 6, y - 2, text=f"P{i + 1}", anchor="sw", fill="#7c9",
                                       font=("Segoe UI", 7), tags="cuts")
        for i, cut in enumerate(chosen):
            y = cut * state["scale"]
            canvas.create_line(ox, y, ox + display_w, y, fill="#ff3b3b", width=2, tags="cuts")
            label = f"CUT {i + 1}  -  {cut:,} px"
            box_w = 8 + len(label) * 7
            canvas.create_rectangle(ox + 4, y - 21, ox + 4 + box_w, y - 3, fill="#000", outline="#ff3b3b", tags="cuts")
            canvas.create_text(ox + 10, y - 12, text=label, anchor="w", fill="#ffd400",
                               font=("Segoe UI", 9, "bold"), tags="cuts")
        refresh_info()
        draw_ruler()

    def update_ruler_marker(event: Any) -> None:
        ruler.delete("cursor")
        canvas.delete("cursor")
        y_image = canvas.canvasy(event.y) / state["scale"]
        if 0 <= y_image <= height:
            sy = y_image * state["scale"]
            ruler.create_line(0, sy, ruler_width - 1, sy, fill="#ffd400", width=1, tags="cursor")
            ruler.create_text(4, sy - 1, text=f"{int(round(y_image)):,}", anchor="sw",
                              fill="#ffd400", font=("Segoe UI", 7, "bold"), tags="cursor")
            ox = state.get("ox", 0)
            canvas.create_line(ox, sy, ox + display_w, sy, fill="#ffd400", width=2,
                               dash=(10, 6), tags="cursor")

    def on_press(event: Any) -> None:
        if boundary_mode:
            boundary = near_boundary(to_image_y(event))
            if boundary is not None:
                push_history()
                if boundary in chosen:
                    chosen.remove(boundary)
                else:
                    chosen.append(boundary)
                    chosen.sort()
                draw_lines()
            return
        y = to_image_y(event)
        index = near_cut(y)
        if index is None:
            push_history()
            chosen.append(int(round(cutoff(y))))
            chosen.sort()
            index = chosen.index(int(round(cutoff(y))))
        state["drag"] = index
        draw_lines()

    def on_motion(event: Any) -> None:
        if boundary_mode or state["drag"] is None:
            return
        value = int(round(cutoff(to_image_y(event))))
        chosen[state["drag"]] = value
        chosen.sort()
        state["drag"] = chosen.index(value)
        draw_lines()

    def on_release(_event: Any) -> None:
        if state["drag"] is not None:
            state["drag"] = None
            chosen[:] = normalize_cuts(chosen, height, boundaries=boundaries)
            draw_lines()

    def on_right_click(event: Any) -> None:
        if boundary_mode:
            boundary = near_boundary(to_image_y(event))
            if boundary is not None and boundary in chosen:
                push_history()
                chosen.remove(boundary)
                draw_lines()
            return
        index = near_cut(to_image_y(event))
        if index is not None:
            push_history()
            chosen.pop(index)
            draw_lines()

    def clear_all(_e: Any = None) -> None:
        if chosen:
            push_history()
            chosen.clear()
            draw_lines()

    def all_boundaries(_e: Any = None) -> None:
        if not boundary_mode or chosen == boundaries:
            return
        push_history()
        chosen[:] = boundaries[:]
        draw_lines()

    def auto_split(_e: Any = None) -> None:
        try:
            step = int(float(every_var.get()))
        except (TypeError, ValueError):
            return
        if step < MIN_PART_HEIGHT * 2:
            return
        push_history()
        if boundary_mode:
            chosen[:] = choose_boundaries_for_max(boundaries, height, step)
        else:
            chosen[:] = normalize_cuts(list(range(step, height, step)), height)
        draw_lines()

    def finish(_e: Any = None) -> None:
        chosen[:] = normalize_cuts(chosen, height, boundaries=boundaries)
        state["ok"] = True
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<ButtonPress-3>", on_right_click)
    canvas.bind("<Motion>", update_ruler_marker)
    canvas.bind("<Leave>", lambda _e: (ruler.delete("cursor"), canvas.delete("cursor")))
    canvas.bind("<Configure>", lambda _e: ruler.yview_moveto(canvas.yview()[0]), add="+")
    ruler.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    root.bind("<Control-z>", undo)
    root.bind("<Return>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())

    row = tk.Frame(right, bg="#222")
    row.pack(side="bottom", fill="x", padx=10, pady=10)
    auto_button = tk.Button(
        row, text="Auto split", command=auto_split, font=("Segoe UI", 9)
    )
    auto_button.pack(side="top", fill="x", pady=2)

    def update_auto_label(*_args: Any) -> None:
        if boundary_mode:
            auto_button.configure(text=f"Auto split, parts <= {every_var.get()} px")
        else:
            auto_button.configure(text=f"Auto split every {every_var.get()} px")

    every_var.trace_add("write", update_auto_label)
    update_auto_label()
    tk.Button(row, text="Clear all cuts", command=clear_all, font=("Segoe UI", 9)).pack(
        side="top", fill="x", pady=2
    )
    if boundary_mode:
        tk.Button(row, text="Cut at every panel edge", command=all_boundaries, font=("Segoe UI", 9)).pack(
            side="top", fill="x", pady=2
        )
    tk.Button(row, text="Undo (Ctrl+Z)", command=undo, font=("Segoe UI", 9)).pack(
        side="top", fill="x", pady=2
    )
    tk.Button(row, text="Save parts (Enter)", command=finish, font=("Segoe UI", 9, "bold")).pack(
        side="top", fill="x", pady=(8, 2)
    )

    state["photo"] = ImageTk.PhotoImage(Image.fromarray(display))
    canvas.create_image(0, 0, image=state["photo"], anchor="nw")
    place_centered(canvas, state, display_w, display_h)
    draw_lines()
    root.after(50, root.focus_force)
    root.mainloop()
    return normalize_cuts(chosen, height, boundaries=boundaries) if state["ok"] else None


def review_panels_gui(
    panels: list[Path],
    heights: list[int],
    cuts: list[int] | None = None,
    boundaries: list[int] | None = None,
    height: int | None = None,
    max_display_width: int = 760,
) -> list[int] | None:
    """Page through the Step 5 panels (Left/Right like the other steps) and add cuts.

    Every panel edge is already a page break; the yellow guide follows the mouse and a
    left-click adds an extra cut inside a panel (splitting it into smaller pages), while
    a right-click removes the nearest extra cut. Returns the extra cut rows, or None if
    cancelled.
    """
    import tkinter as tk
    from PIL import ImageTk

    if not panels or len(panels) != len(heights):
        return None
    starts = [0]
    for h in heights:
        starts.append(starts[-1] + h)
    if height is None:
        height = starts[-1]
    ends = starts[1:]
    boundaries = sorted(
        set(boundaries or [e for e in ends[:-1] if MIN_PART_HEIGHT <= e <= height - MIN_PART_HEIGHT])
    )
    chosen = normalize_cuts(list(cuts or []), height)
    count = len(panels)

    target_width = 0
    for path in panels:
        with Image.open(path) as img:
            target_width = max(target_width, img.size[0])

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1280x900")
    state: dict[str, Any] = {"page": 0, "photo": None, "ok": False, "scale": 1.0,
                             "display_h": 1, "history": []}

    tk.Label(
        root,
        text="Left/Right = panel   |   Panel edges are page breaks   |   "
        "Click image/ruler = add extra cut   |   Right-click = remove extra cut   |   "
        "Ctrl+Z = undo   |   Enter = save   |   Esc = cancel",
        bg="#222", fg="#ddd", font=("Segoe UI", 10),
    ).pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    left = tk.Frame(body, bg="#222")
    left.pack(side="left", fill="both", expand=True)
    ruler_width = 68
    ruler = tk.Canvas(left, width=ruler_width, bg="#181818", highlightthickness=0)
    ruler.pack(side="left", fill="y")
    canvas = tk.Canvas(left, bg="#111", highlightthickness=0)
    vbar = tk.Scrollbar(left, orient="vertical", command=canvas.yview)

    def sync_yview(first: str, last: str) -> None:
        vbar.set(first, last)
        ruler.yview_moveto(first)

    canvas.configure(yscrollcommand=sync_yview)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    ruler.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    bind_recenter(canvas, state)

    right = tk.Frame(body, bg="#222", width=400)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    title = tk.Label(right, bg="#222", fg="#fff", font=("Segoe UI", 11, "bold"), anchor="w", justify="left")
    title.pack(side="top", fill="x", padx=10, pady=(10, 2))
    meta = tk.Label(right, bg="#222", fg="#9ad", font=("Segoe UI", 9), anchor="w", justify="left")
    meta.pack(side="top", fill="x", padx=10, pady=(0, 6))

    info = tk.Label(right, bg="#222", fg="#fff", anchor="nw", justify="left", font=("Segoe UI", 9), wraplength=380)
    info.pack(side="top", fill="x", padx=10, pady=(8, 4))

    footer = tk.Frame(right, bg="#222")
    footer.pack(side="bottom", fill="x", padx=10, pady=10)

    def page_start() -> int:
        return starts[state["page"]]

    def page_end() -> int:
        return ends[state["page"]]

    def push_history() -> None:
        state["history"].append(list(chosen))
        if len(state["history"]) > 100:
            state["history"].pop(0)

    def cuts_on_page() -> list[int]:
        return [cut for cut in chosen if page_start() <= cut <= page_end()]

    def panel_range(y0: int, y1: int) -> tuple[int, int]:
        first = bisect.bisect_right(ends, y0)
        last = bisect.bisect_left(starts, y1) - 1
        return first + 1, max(first + 1, last + 1)

    def refresh_info() -> None:
        effective = merge_cuts(chosen, height, boundaries)
        bounds = split_bounds(height, effective)
        lines = [
            f"Chapter Y: {page_start():,} -> {page_end():,} px  ({page_end() - page_start():,} px)",
            f"Page breaks: {len(effective)}  ->  {len(bounds)} parts",
            "",
        ]
        rows: list[tuple[int | None, tuple[int, int] | None]]
        if len(bounds) <= 12:
            rows = list(enumerate(bounds, start=1))
        else:
            rows = (
                list(enumerate(bounds[:8], start=1))
                + [(None, None)]
                + list(enumerate(bounds[-3:], start=len(bounds) - 2))
            )
        for number, entry in rows:
            if entry is None:
                lines.append("...")
                continue
            y0, y1 = entry
            first, last = panel_range(y0, y1)
            lines.append(f"{number}. {y0:,} -> {y1:,} ({y1 - y0:,} px)  P{first}-{last}")
        lines += ["", "Panel edges are automatic page breaks; click adds an extra cut inside a panel."]
        tall = [i for i, (y0, y1) in enumerate(bounds, start=1) if y1 - y0 > JPEG_MAX_HEIGHT]
        if tall:
            lines.append(
                f"[!] Part(s) {', '.join(str(i) for i in tall)} exceed {JPEG_MAX_HEIGHT:,} px; "
                "extra cuts will be added on save for JPG."
            )
        info.configure(text="\n".join(lines))
        root.title(
            f"Step 6 - split into pages - panel {state['page'] + 1}/{count} - "
            f"{len(effective)} page break(s)"
        )

    def ruler_step() -> int:
        target = 80.0 / max(state["scale"], 0.01)
        for candidate in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000):
            if candidate >= target:
                return candidate
        return 100000

    def draw_ruler() -> None:
        ruler.configure(scrollregion=(0, 0, ruler_width, state["display_h"]))
        ruler.delete("all")
        start, end = page_start(), page_end()
        ruler.create_line(ruler_width - 1, 0, ruler_width - 1, state["display_h"], fill="#333")
        step = ruler_step()
        first_tick = ((start + step - 1) // step) * step
        for y in range(first_tick, end + 1, step):
            sy = (y - start) * state["scale"]
            ruler.create_line(ruler_width - 12, sy, ruler_width - 1, sy, fill="#777")
            if y != start:
                ruler.create_text(ruler_width - 15, sy, text=f"{y:,}", anchor="e",
                                  fill="#bbb", font=("Segoe UI", 7))
        for y, color in ((start, "#6dbb8c"), (end, "#6dbb8c")):
            sy = (y - start) * state["scale"]
            ruler.create_line(ruler_width - 18, sy, ruler_width - 1, sy, fill=color, width=2)
            ruler.create_text(ruler_width - 15, sy, text=f"{y:,}", anchor="e",
                              fill=color, font=("Segoe UI", 7, "bold"))
        for cut in chosen:
            if start <= cut <= end:
                sy = (cut - start) * state["scale"]
                ruler.create_line(0, sy, ruler_width - 1, sy, fill="#ff3b3b", width=2)
                label = "CUT"
                if sy < 14:  # near the top edge: put the label below the line
                    ruler.create_text(4, sy + 1, text=label, anchor="nw", fill="#ff3b3b",
                                      font=("Segoe UI", 8, "bold"))
                else:
                    ruler.create_text(4, sy - 1, text=label, anchor="sw", fill="#ff3b3b",
                                      font=("Segoe UI", 8, "bold"))
        ruler.create_text(ruler_width - 4, 2, text="Y px", anchor="ne", fill="#888", font=("Segoe UI", 7))

    def draw_cut_mark() -> None:
        canvas.delete("cutmark")
        ox = state.get("ox", 0)
        width = state["display_w"]
        height = state["display_h"]

        def label(x: float, y: float, text: str, anchor: str) -> None:
            # Black outline so the label stays readable on any artwork.
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                canvas.create_text(x + dx, y + dy, text=text, fill="#000",
                                   font=("Segoe UI", 11, "bold"), anchor=anchor, tags="cutmark")
            canvas.create_text(x, y, text=text, fill="#ff3b3b",
                               font=("Segoe UI", 11, "bold"), anchor=anchor, tags="cutmark")

        for cut in cuts_on_page():
            y = (cut - page_start()) * state["scale"]
            y = min(max(y, 3.0), max(3.0, height - 4.0))
            canvas.create_line(ox, y, ox + width, y, fill="#ff3b3b", width=3, tags="cutmark")
            above = y > 21
            label(ox + width / 2, y - 5 if above else y + 5,
                  f"CUT Y={cut:,} px", "s" if above else "n")

    def scroll_to_cut(row: int | None) -> None:
        """Scroll to the edge carrying the cut line so the cut is visible right away."""
        if row is None or row not in chosen:
            return
        canvas.update_idletasks()
        if row <= page_start():
            canvas.yview_moveto(0.0)
        elif row >= page_end():
            canvas.yview_moveto(1.0)
        else:
            span = max(1, page_end() - page_start())
            visible = max(canvas.winfo_height(), 300) / max(1, state["display_h"])
            canvas.yview_moveto(max(0.0, min(1.0, (row - page_start()) / span - visible / 2)))

    def show_guide(sy: float) -> None:
        """Draw the yellow row guide in the ruler and across the image."""
        ruler.delete("cursor")
        canvas.delete("cursor")
        if not state.get("display_h") or not (0 <= sy <= state["display_h"]):
            return
        y_local = sy / max(state["scale"], 0.01)
        global_y = int(round(page_start() + y_local))
        ruler.create_line(0, sy, ruler_width - 1, sy, fill="#ffd400", width=1, tags="cursor")
        ruler.create_text(4, sy - 1, text=f"{global_y:,}", anchor="sw",
                          fill="#ffd400", font=("Segoe UI", 7, "bold"), tags="cursor")
        # The same guide across the image, so the cut row is easy to see.
        near_cut = any(
            abs(cut - global_y) <= max(1.0, 4.0 / max(state["scale"], 0.01))
            for cut in chosen
        )
        if not near_cut:
            ox = state.get("ox", 0)
            canvas.create_line(ox, sy, ox + state["display_w"], sy, fill="#ffd400", width=2,
                               dash=(10, 6), tags="cursor")

    def update_ruler_marker(event: Any) -> None:
        show_guide(canvas.canvasy(event.y))

    def render(keep_scroll: bool = False) -> None:
        path = panels[state["page"]]
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if w != target_width:
            # Show the panel as it appears in the stitched chapter (same width as the widest).
            rgb = cv2.resize(rgb, (target_width, heights[state["page"]]), interpolation=cv2.INTER_LANCZOS4)
            h, w = rgb.shape[:2]
        scale = min(1.0, max_display_width / w)
        state["scale"] = scale
        display_w = max(1, int(round(w * scale)))
        display_h = max(1, int(round(h * scale)))
        state["display_w"], state["display_h"] = display_w, display_h
        pil = Image.fromarray(rgb)
        if scale < 1.0:
            pil = pil.resize((display_w, display_h), Image.LANCZOS)
        y_view = canvas.yview()[0] if keep_scroll else 0.0
        canvas.delete("all")
        state["photo"] = ImageTk.PhotoImage(pil)
        canvas.create_image(0, 0, image=state["photo"], anchor="nw")
        place_centered(canvas, state, display_w, display_h)
        canvas.yview_moveto(y_view)
        ruler.yview_moveto(y_view)
        draw_cut_mark()
        draw_ruler()
        refresh_info()
        if not keep_scroll:
            page_cuts = cuts_on_page()
            if page_cuts:
                scroll_to_cut(page_cuts[0])
        title.configure(text=f"Panel {state['page'] + 1}/{count}: {path.name}")
        meta.configure(text=f"Step 5 size: {w} x {heights[state['page']]} px (stitched height)")

    def add_cut(row: int | None) -> None:
        """Add an extra cut inside a panel (panel edges are already page breaks)."""
        if row is None or not state.get("display_h"):
            return
        row = int(row)
        if not (MIN_PART_HEIGHT <= row <= height - MIN_PART_HEIGHT):
            return
        if any(abs(edge - row) < MIN_PART_HEIGHT for edge in boundaries):
            return  # the panel edge already cuts here
        tolerance = max(2.0, 10.0 / max(state["scale"], 0.01))
        if any(abs(cut - row) <= tolerance for cut in chosen):
            return  # already cut here (e.g. the same panel edge seen from the next page)
        if any(abs(cut - row) < MIN_PART_HEIGHT for cut in chosen):
            return  # a part shorter than the minimum is not allowed
        push_history()
        chosen.append(row)
        chosen.sort()
        draw_cut_mark()
        draw_ruler()
        refresh_info()
        scroll_to_cut(row)

    def remove_cut(row: int | None) -> None:
        """Right-click near a cut to remove it (left-click only ever adds)."""
        if row is None or not state.get("display_h") or not chosen:
            return
        tolerance = max(2.0, 10.0 / max(state["scale"], 0.01))
        nearby = min(chosen, key=lambda cut: abs(cut - row), default=None)
        if nearby is None or abs(nearby - row) > tolerance:
            return
        push_history()
        chosen.remove(nearby)
        draw_cut_mark()
        draw_ruler()
        refresh_info()

    def row_at(event: Any, widget: Any) -> int | None:
        if not state.get("display_h"):
            return None
        local_y = widget.canvasy(event.y) / max(state["scale"], 0.01)
        if 0 <= local_y <= page_end() - page_start():
            return page_start() + int(round(local_y))
        return None

    def on_cut_click(event: Any, widget: Any, remove: bool = False) -> None:
        row = row_at(event, widget)
        if remove:
            remove_cut(row)
        else:
            add_cut(row)

    canvas.bind("<ButtonPress-1>", lambda event: on_cut_click(event, canvas))
    canvas.bind("<ButtonPress-3>", lambda event: on_cut_click(event, canvas, remove=True))
    ruler.bind("<ButtonPress-1>", lambda event: on_cut_click(event, ruler))
    ruler.bind("<ButtonPress-3>", lambda event: on_cut_click(event, ruler, remove=True))

    def go(delta: int) -> None:
        new = state["page"] + delta
        if 0 <= new < count:
            state["page"] = new
            render(keep_scroll=False)

    def clear_all(_e: Any = None) -> None:
        if chosen:
            push_history()
            chosen.clear()
            render(keep_scroll=True)

    def undo(_e: Any = None) -> None:
        if state["history"]:
            chosen[:] = state["history"].pop()
            render(keep_scroll=True)

    def finish(_e: Any = None) -> None:
        chosen[:] = normalize_cuts(chosen, height)
        state["ok"] = True
        root.destroy()

    def shortcut(action: Callable[[], None]) -> Callable[[Any], None]:
        def _handler(_e: Any) -> None:
            focus = root.focus_get()
            if isinstance(focus, (tk.Entry, tk.Spinbox)):
                return
            action()

        return _handler

    canvas.bind("<Motion>", update_ruler_marker)
    canvas.bind("<Leave>", lambda _e: (ruler.delete("cursor"), canvas.delete("cursor")))
    ruler.bind("<Motion>", lambda event: show_guide(ruler.canvasy(event.y)))
    ruler.bind("<Leave>", lambda _e: (ruler.delete("cursor"), canvas.delete("cursor")))
    canvas.bind("<Configure>", lambda _e: ruler.yview_moveto(canvas.yview()[0]), add="+")
    root.bind("<Left>", shortcut(lambda: go(-1)))
    root.bind("<Right>", shortcut(lambda: go(1)))
    root.bind("<Control-z>", shortcut(undo))
    root.bind("<Return>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())

    nav = tk.Frame(footer, bg="#222")
    nav.pack(side="bottom", fill="x", pady=2)
    tk.Button(nav, text="< Prev (Left)", command=lambda: go(-1)).pack(side="left", padx=2)
    tk.Button(nav, text="Next (Right) >", command=lambda: go(1)).pack(side="left", padx=2)
    tk.Button(nav, text="Save (Enter)", command=finish).pack(side="right", padx=2)
    row1 = tk.Frame(footer, bg="#222")
    row1.pack(fill="x", pady=2)
    tk.Button(row1, text="Clear extra cuts", command=clear_all, font=("Segoe UI", 8)).pack(
        side="left", fill="x", expand=True, padx=1
    )
    tk.Button(row1, text="Undo", command=undo, font=("Segoe UI", 8)).pack(
        side="left", fill="x", expand=True, padx=1
    )

    render(keep_scroll=False)
    root.after(50, root.focus_force)
    root.mainloop()
    return normalize_cuts(chosen, height) if state["ok"] else None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_cuts(text: str | None) -> list[int]:
    if not text:
        return []
    rows: list[int] = []
    for part in text.replace(";", ",").split(","):
        try:
            rows.append(int(part.strip()))
        except ValueError:
            continue
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 6: split the long chapter into pages (panel edges + extra cuts)."
    )
    parser.add_argument(
        "step5_dir", type=Path,
        help="Step 5 output directory (panel_*.png + layout.json; chapter.jpg / chapter_*.jpg).",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step6').")
    parser.add_argument("--review", action="store_true", help="Open the window to add extra cuts inside panels.")
    parser.add_argument(
        "--cuts", default=None,
        help="Comma-separated extra cut rows, e.g. 12000,26000. Panel edges are always cut.",
    )
    parser.add_argument(
        "--split-every", type=int, default=None,
        help="Maximum page height in pixels; long panels are split further.",
    )
    parser.add_argument("--format", dest="image_format", choices=["png", "jpg", "webp"], default="jpg")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir: Path = args.step5_dir
    output_dir: Path = args.output or input_dir.parent / "step6"

    files = chapter_files(input_dir)
    panels = panel_files(input_dir)
    if files:
        image = load_chapter(files)
    elif panels:
        # --no-stitch / missing chapter.jpg: rebuild the strip from the Step 5 panels.
        image = load_chapter(panels)
    else:
        print(f"No chapter image or Step 5 panels found in {input_dir} - run Step 5 first.")
        return 1
    height = int(image.shape[0])
    heights = panel_heights(input_dir, height, panels)
    boundaries = boundaries_from_heights(heights, height)
    cuts_path = output_dir / CUTS_FILE

    if args.cuts is not None:
        extras = normalize_cuts(parse_cuts(args.cuts), height)
    elif args.split_every:
        fitted = fit_cuts_for_limit(boundaries, height, boundaries, limit=args.split_every)
        extras = [cut for cut in fitted if cut not in set(boundaries)]
    else:
        extras = load_extra_cuts(cuts_path, height)

    if args.review:
        if panels and heights:
            print("Panel edges are page breaks; click to add extra cuts inside panels (Enter = save)...")
            picked = review_panels_gui(panels, heights, extras, boundaries, height)
        else:
            print("Choose the cut points in the window (Enter = save)...")
            picked = review_cuts_gui(image, merge_cuts(extras, height, boundaries), boundaries=boundaries)
        if picked is None:
            print("Review cancelled - nothing was written.")
            return 1
        extras = normalize_cuts(picked, height)

    chosen = merge_cuts(extras, height, boundaries)
    extra_cuts = [cut for cut in chosen if cut not in set(boundaries)]

    limits = {"jpg": JPEG_MAX_HEIGHT, "webp": WEBP_MAX_HEIGHT}
    limit = limits.get(args.image_format.lower())
    if limit:
        fitted = fit_cuts_for_limit(chosen, height, boundaries, limit=limit)
        if fitted != chosen:
            print(f"[!] Added {len(fitted) - len(chosen)} automatic cut(s) so every part is <= {limit:,} px.")
            chosen = fitted
            extra_cuts = [cut for cut in chosen if cut not in set(boundaries)]

    names = write_parts(image, output_dir, chosen, args.image_format)
    save_cuts(cuts_path, height, chosen, boundaries, extra_cuts)
    parts = ", ".join(names)
    mode = f"{len(boundaries)} panel edges + {len(extra_cuts)} extra cut(s)" if boundaries else "free cut rows"
    print(f"Step 6 complete: {height:,} px, {mode} -> {len(names)} part(s) in {output_dir} ({parts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
