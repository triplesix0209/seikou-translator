"""Step 6: split the very long stitched chapter at cut lines chosen by the user."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step2_panels import _save_rgb_array
from seikou_translator.ui import bind_recenter, place_centered

CUTS_FILE = "cuts.json"
MIN_PART_HEIGHT = 20  # px - a part must be at least this tall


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
    boundaries: list[int] = []
    y = 0
    for h in heights[:-1]:
        y += h
        if MIN_PART_HEIGHT <= y <= height - MIN_PART_HEIGHT:
            boundaries.append(y)
    return sorted(set(boundaries))


def normalize_cuts(
    cuts: list[Any],
    height: int,
    min_part: int = MIN_PART_HEIGHT,
    boundaries: list[int] | None = None,
) -> list[int]:
    """Sorted, de-duplicated cut rows that leave a usable part above and below.

    When ``boundaries`` is given (Step 5 panel edges), each cut is snapped to the
    nearest panel boundary so parts never cut through a panel.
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
    return sorted(rows)


def choose_boundaries_for_max(boundaries: list[int], height: int, max_part: int) -> list[int]:
    """Panel boundaries that keep every part no taller than ``max_part``.

    A single panel taller than the limit cannot be cut (that would cut through the
    artwork), so it becomes a part of its own and may exceed the limit.
    """
    if max_part <= 0:
        return []
    bounds = sorted(set(boundaries))
    chosen: list[int] = []
    start = 0
    while start < height:
        if height - start <= max_part:
            break
        candidates = [b for b in bounds if start < b <= start + max_part]
        if candidates:
            cut = max(candidates)
        else:
            later = [b for b in bounds if b > start]
            cut = min(later) if later else height
        if cut >= height or cut <= start:
            break
        chosen.append(cut)
        start = cut
    return chosen


def load_cuts(path: Path, height: int, boundaries: list[int] | None = None) -> list[int]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("cuts", []) if isinstance(data, dict) else data
    return normalize_cuts(rows, height, boundaries=boundaries)


def save_cuts(path: Path, height: int, cuts: list[int], boundaries: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"height": int(height), "cuts": [int(c) for c in cuts], "parts": len(cuts) + 1}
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
        y_image = canvas.canvasy(event.y) / state["scale"]
        if 0 <= y_image <= height:
            sy = y_image * state["scale"]
            ruler.create_line(0, sy, ruler_width - 1, sy, fill="#ffd400", width=1, tags="cursor")
            ruler.create_text(4, sy - 1, text=f"{int(round(y_image)):,}", anchor="sw",
                              fill="#ffd400", font=("Segoe UI", 7, "bold"), tags="cursor")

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
    canvas.bind("<Leave>", lambda _e: ruler.delete("cursor"))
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
        description="Step 6: split the long chapter at Step 5 panel boundaries."
    )
    parser.add_argument(
        "step5_dir", type=Path,
        help="Step 5 output directory (panel_*.png + layout.json; chapter.jpg / chapter_*.jpg).",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step6').")
    parser.add_argument("--review", action="store_true", help="Open the window to pick panel boundaries as cuts.")
    parser.add_argument(
        "--cuts", default=None,
        help="Comma-separated cut rows (snapped to the nearest panel boundary), e.g. 12000,26000.",
    )
    parser.add_argument(
        "--split-every", type=int, default=None,
        help="Maximum part height in pixels; cuts are placed on panel boundaries.",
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
    boundaries = panel_boundaries(input_dir, height, panels)
    cuts_path = output_dir / CUTS_FILE

    if args.cuts is not None:
        chosen = normalize_cuts(parse_cuts(args.cuts), height, boundaries=boundaries)
    elif args.split_every:
        chosen = (
            choose_boundaries_for_max(boundaries, height, args.split_every)
            if boundaries else
            normalize_cuts(list(range(args.split_every, height, args.split_every)), height)
        )
    else:
        chosen = load_cuts(cuts_path, height, boundaries=boundaries)

    if args.review:
        print("Choose the cut points on Step 5 panel boundaries in the window (Enter = save)...")
        picked = review_cuts_gui(image, chosen, boundaries=boundaries)
        if picked is None:
            print("Review cancelled - nothing was written.")
            return 1
        chosen = picked

    names = write_parts(image, output_dir, chosen, args.image_format)
    save_cuts(cuts_path, height, chosen, boundaries)
    parts = ", ".join(names)
    mode = f"{len(boundaries)} panel boundaries" if boundaries else "free cut rows"
    print(f"Step 6 complete: {height:,} px, {mode} -> {len(names)} part(s) in {output_dir} ({parts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
