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
            p if p.shape[1] == width else cv2.resize(p, (width, int(round(p.shape[0] * width / p.shape[1]))))
            for p in parts
        ]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def normalize_cuts(cuts: list[Any], height: int, min_part: int = MIN_PART_HEIGHT) -> list[int]:
    """Sorted, de-duplicated cut rows that leave a usable part above and below."""
    rows: set[int] = set()
    for cut in cuts or []:
        try:
            value = int(round(float(cut)))
        except (TypeError, ValueError):
            continue
        if min_part <= value <= height - min_part:
            rows.add(value)
    return sorted(rows)


def load_cuts(path: Path, height: int) -> list[int]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("cuts", []) if isinstance(data, dict) else data
    return normalize_cuts(rows, height)


def save_cuts(path: Path, height: int, cuts: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"height": int(height), "cuts": [int(c) for c in cuts], "parts": len(cuts) + 1}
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
    max_display_width: int = 760,
    max_display_height: int = 18000,
) -> list[int] | None:
    """Show the long chapter; click to add a cut, drag to move, right-click to delete.

    Returns the chosen cut rows (empty = keep the chapter whole), or None if cancelled.
    """
    import tkinter as tk
    from PIL import ImageTk

    height, width = image.shape[:2]
    scale = min(1.0, max_display_width / width, max_display_height / height)
    display_w = max(1, int(round(width * scale)))
    display_h = max(1, int(round(height * scale)))
    display = image if scale >= 1.0 else cv2.resize(image, (display_w, display_h), interpolation=cv2.INTER_AREA)

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1180x920")
    state: dict[str, Any] = {"photo": None, "ok": False, "drag": None, "history": [], "scale": scale}
    chosen = normalize_cuts(list(cuts or []), height)

    tk.Label(
        root,
        text="Click the image = add a cut line   |   drag a line = move   |   right-click a line = delete   |   "
        "Ctrl+Z = undo   |   Enter = save   |   Esc = cancel",
        bg="#222", fg="#ddd", font=("Segoe UI", 10),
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

    right = tk.Frame(body, bg="#222", width=310)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    info = tk.Label(right, bg="#222", fg="#fff", anchor="nw", justify="left", font=("Segoe UI", 10), wraplength=290)
    info.pack(side="top", fill="x", padx=10, pady=(10, 6))

    tk.Label(right, text="Split automatically every:", bg="#222", fg="#ddd",
             font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=10, pady=(8, 0))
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
            lines.append(f"{number}. {y0:,} -> {y1:,} px  ({y1 - y0:,} px)")
        lines += ["", "No cuts = keep the chapter as one image."]
        info.configure(text="\n".join(lines))

    def draw_lines() -> None:
        canvas.delete("cuts")
        ox = state.get("ox", 0)
        for i, cut in enumerate(chosen):
            y = cut * state["scale"]
            canvas.create_line(ox, y, ox + display_w, y, fill="#ff3b3b", width=2, tags="cuts")
            label = f"CUT {i + 1}  -  {cut:,} px"
            box_w = 8 + len(label) * 7
            canvas.create_rectangle(ox + 4, y - 21, ox + 4 + box_w, y - 3, fill="#000", outline="#ff3b3b", tags="cuts")
            canvas.create_text(ox + 10, y - 12, text=label, anchor="w", fill="#ffd400",
                               font=("Segoe UI", 9, "bold"), tags="cuts")
        refresh_info()

    def on_press(event: Any) -> None:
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
        if state["drag"] is None:
            return
        value = int(round(cutoff(to_image_y(event))))
        chosen[state["drag"]] = value
        chosen.sort()
        state["drag"] = chosen.index(value)
        draw_lines()

    def on_release(_event: Any) -> None:
        if state["drag"] is not None:
            state["drag"] = None
            chosen[:] = normalize_cuts(chosen, height)
            draw_lines()

    def on_right_click(event: Any) -> None:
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

    def auto_split(_e: Any = None) -> None:
        try:
            step = int(float(every_var.get()))
        except (TypeError, ValueError):
            return
        if step < MIN_PART_HEIGHT * 2:
            return
        push_history()
        chosen[:] = normalize_cuts(list(range(step, height, step)), height)
        draw_lines()

    def finish(_e: Any = None) -> None:
        chosen[:] = normalize_cuts(chosen, height)
        state["ok"] = True
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<ButtonPress-3>", on_right_click)
    root.bind("<Control-z>", undo)
    root.bind("<Return>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())

    row = tk.Frame(right, bg="#222")
    row.pack(side="bottom", fill="x", padx=10, pady=10)
    auto_button = tk.Button(
        row, text=f"Auto split every {every_var.get()} px", command=auto_split, font=("Segoe UI", 9)
    )
    auto_button.pack(side="top", fill="x", pady=2)

    def update_auto_label(*_args: Any) -> None:
        auto_button.configure(text=f"Auto split every {every_var.get()} px")

    every_var.trace_add("write", update_auto_label)
    tk.Button(row, text="Clear all cuts", command=clear_all, font=("Segoe UI", 9)).pack(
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
    parser = argparse.ArgumentParser(description="Step 6: split the long chapter image at chosen cut lines.")
    parser.add_argument("step5_dir", type=Path, help="Step 5 output directory (chapter.jpg / chapter_*.jpg).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step6').")
    parser.add_argument("--review", action="store_true", help="Open the window to place the cut lines.")
    parser.add_argument("--cuts", default=None, help="Comma-separated cut rows, e.g. 12000,26000 (skips the window).")
    parser.add_argument("--split-every", type=int, default=None, help="Automatic cut distance in pixels.")
    parser.add_argument("--format", dest="image_format", choices=["png", "jpg", "webp"], default="jpg")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir: Path = args.step5_dir
    output_dir: Path = args.output or input_dir.parent / "step6"

    files = chapter_files(input_dir)
    if not files:
        print(f"No chapter image found in {input_dir} - run Step 5 first.")
        return 1
    image = load_chapter(files)
    height = int(image.shape[0])
    cuts_path = output_dir / CUTS_FILE

    if args.cuts is not None:
        chosen = normalize_cuts(parse_cuts(args.cuts), height)
    elif args.split_every:
        chosen = normalize_cuts(list(range(args.split_every, height, args.split_every)), height)
    else:
        chosen = load_cuts(cuts_path, height)

    if args.review:
        print("Choose the cut lines in the window (Enter = save)...")
        picked = review_cuts_gui(image, chosen)
        if picked is None:
            print("Review cancelled - nothing was written.")
            return 1
        chosen = picked

    names = write_parts(image, output_dir, chosen, args.image_format)
    save_cuts(cuts_path, height, chosen)
    parts = ", ".join(names)
    print(f"Step 6 complete: {height:,} px -> {len(names)} part(s) in {output_dir} ({parts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
