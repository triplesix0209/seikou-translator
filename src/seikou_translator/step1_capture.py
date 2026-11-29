"""Step 1: Auto-scroll screenshot capture and overlap trimming."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step2_panels import _save_rgb_array, list_image_files, process_chapter

Region = tuple[int, int, int, int]  # (left, top, width, height)


def enable_windows_dpi_awareness() -> None:
    """Align cursor coordinates and screen capture pixels on Windows DPI-scaled displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def select_region_interactive() -> Region:
    """Interactively pick (left, top, width, height) using two cursor positions."""
    enable_windows_dpi_awareness()
    import pyautogui

    print("Chon vung doc truyen (di chuyen chuot toi goc va nhan Enter):")
    input("1. Dua chuot toi GOC TREN-BEN TRAI cua khung truyen roi nhan Enter...")
    x1, y1 = pyautogui.position()
    print(f"   -> Goc tren-trai: ({x1}, {y1})")

    input("2. Dua chuot toi GOC DUOI-BEN PHAI cua khung truyen roi nhan Enter...")
    x2, y2 = pyautogui.position()
    print(f"   -> Goc duoi-phai: ({x2}, {y2})")

    left = min(int(x1), int(x2))
    top = min(int(y1), int(y2))
    width = abs(int(x2) - int(x1))
    height = abs(int(y2) - int(y1))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid capture region selected: {(left, top, width, height)}")

    region: Region = (left, top, width, height)
    print(f"Da chon vung: --region {left} {top} {width} {height}")
    return region


def frames_are_similar(a: np.ndarray, b: np.ndarray, threshold: float = 1.5) -> bool:
    """Return True if two RGB frames have matching shapes and low mean absolute diff."""
    if a.shape != b.shape:
        return False
    mae = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
    return mae <= threshold


def detect_static_vertical_margins(
    frames: list[np.ndarray],
    change_threshold: float = 2.0,
    max_margin_ratio: float = 0.3,
) -> tuple[int, int]:
    """Detect frozen top/bottom UI bars (e.g. window title bar) across frames."""
    if len(frames) < 2:
        return 0, 0

    first_shape = frames[0].shape
    if len(first_shape) < 2 or any(f.shape != first_shape for f in frames):
        return 0, 0

    height = first_shape[0]
    if height < 4:
        return 0, 0

    sample_count = min(len(frames), 20)
    indices = np.linspace(0, len(frames) - 1, sample_count, dtype=int)
    stack = np.stack([frames[int(i)] for i in indices], axis=0).astype(np.float32)
    row_change = np.mean(np.std(stack, axis=0), axis=(1, 2))

    max_margin = int(height * max_margin_ratio)
    top_static = 0
    while top_static < max_margin and float(row_change[top_static]) < change_threshold:
        top_static += 1

    bot_static = 0
    while bot_static < max_margin and float(row_change[height - 1 - bot_static]) < change_threshold:
        bot_static += 1

    if top_static + bot_static >= height // 2:
        return 0, 0

    return top_static, bot_static


def crop_static_vertical_margins(
    frames: list[np.ndarray],
    change_threshold: float = 2.0,
    max_margin_ratio: float = 0.3,
) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Crop frozen top/bottom margins detected across frames."""
    top_static, bot_static = detect_static_vertical_margins(
        frames,
        change_threshold=change_threshold,
        max_margin_ratio=max_margin_ratio,
    )
    if top_static == 0 and bot_static == 0:
        return frames, (0, 0)

    height = frames[0].shape[0]
    end_y = height - bot_static
    return [frame[top_static:end_y] for frame in frames], (top_static, bot_static)


def find_vertical_overlap(
    prev_img: np.ndarray,
    curr_img: np.ndarray,
    min_overlap: int = 20,
    max_overlap_ratio: float = 0.96,
    max_mae: float = 8.0,
    min_corr: float = 0.90,
) -> int:
    """Find vertical pixel overlap between the bottom of prev_img and top of curr_img."""
    prev_h, prev_w = prev_img.shape[:2]
    curr_h, curr_w = curr_img.shape[:2]
    if prev_w != curr_w or prev_h == 0 or curr_h == 0:
        return 0

    if prev_img.shape == curr_img.shape and frames_are_similar(
        prev_img, curr_img, threshold=max_mae / 2.0
    ):
        return curr_h

    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_RGB2GRAY)

    band_h = min(100, curr_h // 5)
    if band_h < 8:
        return 0

    step = max(1, band_h // 4)
    max_overlap = min(prev_h - 1, int(min(prev_h, curr_h) * max_overlap_ratio))
    if max_overlap < min_overlap:
        return 0

    search_limit = max(1, int(curr_h * 0.75) - band_h + 1)
    candidates = [
        (float(np.std(curr_gray[y : y + band_h])), y)
        for y in range(0, search_limit, step)
    ]
    candidates = [item for item in candidates if item[0] >= 3.0]
    candidates.sort(key=lambda item: item[0], reverse=True)

    best_overlap = 0
    best_mae = float("inf")
    for _, template_y in candidates[:5]:
        template = curr_gray[template_y : template_y + band_h]
        result = cv2.matchTemplate(prev_gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if float(max_val) < min_corr:
            continue

        match_y = int(max_loc[1])
        overlap = prev_h - match_y + template_y
        if overlap < min_overlap or overlap > max_overlap:
            continue

        prev_overlap = prev_img[prev_h - overlap :].astype(np.float32)
        curr_overlap = curr_img[:overlap].astype(np.float32)
        mae = float(np.mean(np.abs(prev_overlap - curr_overlap)))
        if mae <= max_mae and mae < best_mae:
            best_mae = mae
            best_overlap = int(overlap)

    return best_overlap


def trim_overlapping_frames(
    frames: list[np.ndarray],
    min_overlap: int = 20,
    max_overlap_ratio: float = 0.96,
    max_mae: float = 8.0,
) -> tuple[list[np.ndarray], list[int]]:
    """Trim vertical overlaps between consecutive screenshots."""
    if not frames:
        return [], []

    trimmed: list[np.ndarray] = [frames[0]]
    overlaps: list[int] = []
    for i in range(1, len(frames)):
        overlap = find_vertical_overlap(
            frames[i - 1],
            frames[i],
            min_overlap=min_overlap,
            max_overlap_ratio=max_overlap_ratio,
            max_mae=max_mae,
        )
        overlaps.append(overlap)
        if overlap < frames[i].shape[0]:
            trimmed.append(frames[i][overlap:])

    return trimmed, overlaps


def _make_default_grab_fn() -> Callable[[Region], np.ndarray]:
    """Create a screen-grabber backed by mss."""
    import mss

    sct = mss.mss()

    def _grab(region: Region) -> np.ndarray:
        left, top, width, height = region
        shot = sct.grab({"left": left, "top": top, "width": width, "height": height})
        bgra = np.asarray(shot, dtype=np.uint8)
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)

    return _grab


def _make_default_scroll_fn(
    region: Region,
    scroll_method: str,
    scroll_amount: int,
) -> tuple[Callable[[], None], type[BaseException]]:
    """Create a scroller backed by pyautogui and return its failsafe exception type."""
    import pyautogui

    pyautogui.FAILSAFE = True
    cx = region[0] + region[2] // 2
    cy = region[1] + region[3] // 2

    def _scroll() -> None:
        pyautogui.moveTo(cx, cy)
        if scroll_method == "wheel":
            pyautogui.scroll(-abs(scroll_amount))
        elif scroll_method == "pagedown":
            pyautogui.press("pagedown")
        elif scroll_method == "down":
            pyautogui.press("down", presses=max(1, scroll_amount))
        else:
            raise ValueError(f"Unsupported scroll_method: {scroll_method}")

    return _scroll, pyautogui.FailSafeException


def _write_trimmed_outputs(
    trimmed_slices: list[np.ndarray],
    overlaps: list[int],
    static_crop: tuple[int, int],
    captured_frames: int,
    output_dir: Path,
    ext: str,
    region: list[int] | None,
    scroll_method: str,
) -> dict[str, Any]:
    """Save trimmed slices and capture.json manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []
    for idx, sl in enumerate(trimmed_slices, start=1):
        filename = f"{idx:04d}.{ext}"
        _save_rgb_array(sl, output_dir / filename, ext)
        saved_files.append(filename)

    manifest: dict[str, Any] = {
        "region": region,
        "captured_frames": captured_frames,
        "saved_slices": len(saved_files),
        "static_crop": {"top": static_crop[0], "bottom": static_crop[1]},
        "overlaps": overlaps,
        "scroll_method": scroll_method,
        "files": saved_files,
    }
    (output_dir / "capture.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def reprocess_captured_dir(
    input_dir: Path,
    output_dir: Path,
    image_format: str = "png",
) -> dict[str, Any]:
    """Re-run static margin cropping and overlap trimming on already-captured images."""
    ext = image_format.lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError(f"Unsupported image_format: {image_format}")

    image_paths = list_image_files(input_dir)
    frames: list[np.ndarray] = []
    for path in image_paths:
        with Image.open(path) as img:
            frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8))

    cropped_frames, static_crop = crop_static_vertical_margins(frames)
    trimmed_slices, overlaps = trim_overlapping_frames(cropped_frames)
    return _write_trimmed_outputs(
        trimmed_slices=trimmed_slices,
        overlaps=overlaps,
        static_crop=static_crop,
        captured_frames=len(frames),
        output_dir=output_dir,
        ext=ext,
        region=None,
        scroll_method="reprocess",
    )


def capture_scrolling_region(
    region: Region,
    output_dir: Path,
    scroll_method: str = "wheel",
    scroll_amount: int = 1200,
    interval: float = 0.6,
    delay: float = 3.0,
    max_frames: int = 200,
    stop_threshold: float = 1.5,
    stop_repeats: int = 2,
    keep_raw: bool = False,
    image_format: str = "png",
    grab_fn: Callable[[Region], np.ndarray] | None = None,
    scroll_fn: Callable[[], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Auto-scroll and capture a screen region until the end of the chapter."""
    if scroll_method not in {"wheel", "pagedown", "down"}:
        raise ValueError(f"Unsupported scroll_method: {scroll_method}")

    ext = image_format.lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError(f"Unsupported image_format: {image_format}")

    if grab_fn is None:
        enable_windows_dpi_awareness()
        grab_fn = _make_default_grab_fn()

    interrupt_types: tuple[type[BaseException], ...] = (KeyboardInterrupt,)
    if scroll_fn is None:
        enable_windows_dpi_awareness()
        scroll_fn, failsafe_exc = _make_default_scroll_fn(region, scroll_method, scroll_amount)
        interrupt_types = (KeyboardInterrupt, failsafe_exc)

    if sleep_fn is None:
        sleep_fn = time.sleep

    if delay > 0:
        sleep_fn(delay)

    frames: list[np.ndarray] = []
    unchanged_count = 0

    try:
        for _ in range(max_frames):
            frame = grab_fn(region)
            if frames and frames_are_similar(frames[-1], frame, threshold=stop_threshold):
                unchanged_count += 1
                if unchanged_count >= stop_repeats:
                    break
            else:
                unchanged_count = 0
                frames.append(frame)

            if len(frames) >= max_frames:
                break

            scroll_fn()
            if interval > 0:
                sleep_fn(interval)
    except interrupt_types:
        pass

    if not frames:
        raise RuntimeError("No frames were captured.")

    if keep_raw:
        raw_dir = output_dir / "raw_frames"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for idx, raw_frame in enumerate(frames, start=1):
            _save_rgb_array(raw_frame, raw_dir / f"frame_{idx:04d}.{ext}", ext)

    cropped_frames, static_crop = crop_static_vertical_margins(frames)
    trimmed_slices, overlaps = trim_overlapping_frames(cropped_frames)

    return _write_trimmed_outputs(
        trimmed_slices=trimmed_slices,
        overlaps=overlaps,
        static_crop=static_crop,
        captured_frames=len(frames),
        output_dir=output_dir,
        ext=ext,
        region=list(region),
        scroll_method=scroll_method,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Step 1."""
    parser = argparse.ArgumentParser(
        description="Step 1: Auto-scroll capture a reading region and trim overlapping frames."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("input/chap01"),
        help="Directory to save trimmed raw slices and capture.json.",
    )
    parser.add_argument(
        "--region",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
        help="Screen region to capture. Omit to pick interactively with the mouse.",
    )
    parser.add_argument(
        "--scroll-method",
        choices=["wheel", "pagedown", "down"],
        default="wheel",
        help="How to scroll between screenshots.",
    )
    parser.add_argument(
        "--scroll-amount",
        type=int,
        default=1200,
        help="Scroll wheel clicks (or key presses for 'down') per step.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.6,
        help="Seconds to wait after scrolling before taking the next screenshot.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Countdown (seconds) before starting capture.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=200,
        help="Maximum number of unique frames to capture.",
    )
    parser.add_argument(
        "--stop-repeats",
        type=int,
        default=2,
        help="Stop after this many consecutive unchanged frames.",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Also save untrimmed raw screenshots under raw_frames/.",
    )
    parser.add_argument(
        "--format",
        dest="image_format",
        choices=["png", "jpg", "webp"],
        default="png",
        help="Output image format.",
    )
    parser.add_argument(
        "--reprocess",
        type=Path,
        default=None,
        metavar="INPUT_DIR",
        help="Re-run static header cropping & overlap trimming on existing images instead of capturing.",
    )
    parser.add_argument(
        "--run-step2",
        action="store_true",
        help="Automatically run Step 2 (stitch & split panels) after capturing.",
    )
    parser.add_argument(
        "--panels-output",
        type=Path,
        default=Path("output/step2_panels"),
        help="Output directory for Step 2 panels when --run-step2 is set.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Step 1."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.reprocess is not None:
        manifest = reprocess_captured_dir(
            input_dir=args.reprocess,
            output_dir=args.output,
            image_format=args.image_format,
        )
        print(
            f"Reprocessed {manifest['captured_frames']} frames "
            f"(cropped top={manifest['static_crop']['top']}px, bottom={manifest['static_crop']['bottom']}px) -> "
            f"{manifest['saved_slices']} trimmed slices saved to {args.output}"
        )
    else:
        region: Region = (
            tuple(args.region)  # type: ignore[assignment]
            if args.region is not None
            else select_region_interactive()
        )

        if args.delay > 0:
            print(
                f"Bat dau chup sau {args.delay:.1f}s... "
                "(Di chuyen chuot ve goc tren-trai (0,0) hoac Ctrl+C de dung som)"
            )

        manifest = capture_scrolling_region(
            region=region,
            output_dir=args.output,
            scroll_method=args.scroll_method,
            scroll_amount=args.scroll_amount,
            interval=args.interval,
            delay=args.delay,
            max_frames=args.max_frames,
            stop_repeats=args.stop_repeats,
            keep_raw=args.keep_raw,
            image_format=args.image_format,
        )
        print(
            f"Captured {manifest['captured_frames']} frames -> "
            f"{manifest['saved_slices']} trimmed slices saved to {args.output}"
        )

    if args.run_step2:
        step2_manifest = process_chapter(
            input_dir=args.output,
            output_dir=args.panels_output,
            image_format=args.image_format,
        )
        print(
            f"Step 2 complete: {len(step2_manifest['panels'])} panels saved to {args.panels_output}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
