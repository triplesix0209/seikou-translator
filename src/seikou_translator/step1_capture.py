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
WHEEL_NOTCH = 120  # one mouse-wheel "click" in Windows wheel units
MAX_NOTCHES = 40
DRAG_RATIO = 0.6  # click-drag scroll distance as a fraction of the region height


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

    print("Select the reading area (move the mouse to each corner and press Enter):")
    input("1. Move the mouse to the TOP-LEFT corner of the comic area, then press Enter...")
    x1, y1 = pyautogui.position()
    print(f"   -> Top-left: ({x1}, {y1})")

    input("2. Move the mouse to the BOTTOM-RIGHT corner of the comic area, then press Enter...")
    x2, y2 = pyautogui.position()
    print(f"   -> Bottom-right: ({x2}, {y2})")

    left = min(int(x1), int(x2))
    top = min(int(y1), int(y2))
    width = abs(int(x2) - int(x1))
    height = abs(int(y2) - int(y1))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid capture region selected: {(left, top, width, height)}")

    region: Region = (left, top, width, height)
    print(f"Selected region: --region {left} {top} {width} {height}")
    return region


def _virtual_screen_bounds() -> Region:
    """Return (left, top, width, height) covering all monitors (physical pixels)."""
    if sys.platform == "win32":
        try:
            metrics = ctypes.windll.user32.GetSystemMetrics
            left, top = int(metrics(76)), int(metrics(77))  # SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN
            width, height = int(metrics(78)), int(metrics(79))  # SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN
            if width > 0 and height > 0:
                return (left, top, width, height)
        except Exception:
            pass
    import pyautogui

    width, height = pyautogui.size()
    return (0, 0, int(width), int(height))


WindowEntry = tuple[Region, list[Region]]  # (top-level rect, descendant rects)


def list_window_regions(min_size: int = 60) -> list[WindowEntry]:
    """List visible top-level windows (front to back) with their child-window rects (Windows).

    Child windows matter: e.g. a browser's page-content widget excludes tabs/address bar.
    Rects are physical pixels (call enable_windows_dpi_awareness first).
    """
    if sys.platform != "win32":
        return []
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    dwmapi = ctypes.windll.dwmapi
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def rect_of(hwnd: Any, top_level: bool) -> Region | None:
        r = wintypes.RECT()
        ok = False
        if top_level:
            # Extended frame bounds skip the invisible resize borders of Win10/11 windows.
            ok = dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(r), ctypes.sizeof(r)) == 0
        if not ok and not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        w, h = r.right - r.left, r.bottom - r.top
        if w < min_size or h < min_size:
            return None
        return (int(r.left), int(r.top), int(w), int(h))

    def is_cloaked(hwnd: Any) -> bool:
        cloaked = ctypes.c_int(0)
        dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        return bool(cloaked.value)

    entries: list[WindowEntry] = []

    def on_top(hwnd: Any, _lp: Any) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd) or is_cloaked(hwnd):
            return True
        top = rect_of(hwnd, top_level=True)
        if top is None:
            return True
        children: list[Region] = []

        def on_child(child: Any, _lp2: Any) -> bool:
            if user32.IsWindowVisible(child):
                rc = rect_of(child, top_level=False)
                if rc is not None:
                    children.append(rc)
            return True

        user32.EnumChildWindows(hwnd, enum_proc_t(on_child), 0)
        entries.append((top, children))
        return True

    try:
        user32.EnumWindows(enum_proc_t(on_top), 0)  # z-order: front to back
    except Exception:
        return []
    return entries


def _contains(rect: Region, x: int, y: int) -> bool:
    left, top, w, h = rect
    return left <= x < left + w and top <= y < top + h


def window_candidates_at(windows: list[WindowEntry], x: int, y: int) -> list[Region]:
    """Rects under (x, y) in the front-most window, smallest (innermost) first."""
    for top, children in windows:
        if not _contains(top, x, y):
            continue
        inner = {c for c in children if _contains(c, x, y)}
        inner.discard(top)
        ordered = sorted(inner, key=lambda r: r[2] * r[3])
        return ordered + [top]
    return []


def select_region_drag() -> Region:
    """Pick a capture region on a dimmed full-screen overlay.

    Hover highlights the window (or inner child window, e.g. a browser's page area)
    under the cursor, like ShareX; click to take it, mouse wheel to switch between
    inner/outer windows. Click-drag still draws a rectangle by hand.
    """
    enable_windows_dpi_awareness()
    import tkinter as tk

    vleft, vtop, vwidth, vheight = _virtual_screen_bounds()
    # Snapshot windows before the overlay exists, so the overlay itself is not listed.
    windows = list_window_regions()
    print(
        "Hover a window and CLICK to capture it (mouse wheel = inner/outer area), "
        "or DRAG to select by hand. Right-click to reset, Esc to cancel..."
    )

    root = tk.Tk()
    root.overrideredirect(True)
    root.geometry(f"{vwidth}x{vheight}{vleft:+d}{vtop:+d}")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.3)
    root.configure(bg="black", cursor="crosshair")

    canvas = tk.Canvas(root, bg="black", highlightthickness=0, cursor="crosshair")
    canvas.pack(fill="both", expand=True)

    state: dict[str, Any] = {
        "start": None, "rect": None, "result": None,
        "hover": [], "hover_idx": 0, "hover_rect": None, "hover_point": None,
    }

    def clip(rect: Region) -> Region:
        left, top, w, h = rect
        x1, y1 = max(left, vleft), max(top, vtop)
        x2, y2 = min(left + w, vleft + vwidth), min(top + h, vtop + vheight)
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def draw_hover() -> None:
        if state["hover_rect"] is not None:
            canvas.delete(state["hover_rect"])
            state["hover_rect"] = None
        if not state["hover"] or state["start"] is not None:
            return
        left, top, w, h = clip(state["hover"][state["hover_idx"]])
        x, y = left - vleft, top - vtop
        state["hover_rect"] = canvas.create_rectangle(
            x, y, x + w, y + h, outline="#00c8ff", width=4, fill="white"
        )

    def on_motion(event: Any) -> None:
        if state["start"] is not None:
            return
        cands = window_candidates_at(windows, int(event.x_root), int(event.y_root))
        if cands != state["hover"]:
            state["hover"] = cands
            state["hover_idx"] = 0
            draw_hover()

    def on_wheel(event: Any) -> None:
        if not state["hover"]:
            return
        step = 1 if event.delta > 0 else -1  # wheel up = bigger (outer) area
        state["hover_idx"] = max(0, min(len(state["hover"]) - 1, state["hover_idx"] + step))
        draw_hover()

    def on_press(event: Any) -> None:
        state["start"] = (event.x_root, event.y_root, event.x, event.y)
        if state["rect"] is not None:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="red", width=3, fill="white"
        )

    def on_drag(event: Any) -> None:
        if state["start"] is None or state["rect"] is None:
            return
        _, _, cx, cy = state["start"]
        canvas.coords(state["rect"], cx, cy, event.x, event.y)
        if state["hover_rect"] is not None:
            canvas.delete(state["hover_rect"])
            state["hover_rect"] = None

    def on_release(event: Any) -> None:
        if state["start"] is None:
            return
        x1, y1, _, _ = state["start"]
        x2, y2 = event.x_root, event.y_root
        left, top = min(x1, x2), min(y1, y2)
        width, height = abs(x2 - x1), abs(y2 - y1)
        if width < 10 or height < 10:
            # A click (not a drag): take the highlighted window, if any.
            state["start"] = None
            if state["rect"] is not None:
                canvas.delete(state["rect"])
                state["rect"] = None
            if state["hover"]:
                picked = clip(state["hover"][state["hover_idx"]])
                if picked[2] >= 10 and picked[3] >= 10:
                    state["result"] = picked
                    root.destroy()
                    return
            draw_hover()
            return
        state["result"] = (int(left), int(top), int(width), int(height))
        root.destroy()

    def on_cancel(_event: Any = None) -> None:
        root.destroy()

    def on_reset(_event: Any = None) -> None:
        """Right-click: drop the current rectangle so the user can drag again."""
        state["start"] = None
        if state["rect"] is not None:
            canvas.delete(state["rect"])
            state["rect"] = None
        draw_hover()

    canvas.bind("<Motion>", on_motion)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<ButtonPress-3>", on_reset)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", on_cancel)
    root.after(50, root.focus_force)
    root.mainloop()

    region = state["result"]
    if region is None:
        raise KeyboardInterrupt("Region selection cancelled.")

    left, top, width, height = region
    print(f"Selected region: --region {left} {top} {width} {height}")
    # Give the overlay time to disappear before the first screenshot.
    time.sleep(0.3)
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
    # Also try every textured band near the top of curr_img (top-down), so small overlaps
    # are still found: when the page scrolled far, only the first few hundred px overlap
    # and the most textured bands may all sit below that.
    top_limit = max(1, int(curr_h * 0.35) - band_h + 1)
    top_candidates = sorted((item for item in candidates if item[1] < top_limit), key=lambda item: item[1])
    chosen: list[int] = []
    for _, y in candidates[:5] + top_candidates:
        if y not in chosen:
            chosen.append(y)

    best_overlap = 0
    best_mae = float("inf")
    for template_y in chosen:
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


def is_running_as_admin() -> bool:
    """True if this process is elevated (Run as administrator)."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def window_needs_admin(x: int, y: int) -> tuple[bool, str]:
    """Return (elevated, title) for the top-level window under screen point (x, y).

    Windows (UIPI) silently drops mouse/keyboard input that a normal process sends to
    a window running as administrator, so scrolling such a window (e.g. Androws)
    only works when this program is elevated too.
    """
    if sys.platform != "win32":
        return False, ""
    try:
        from ctypes import wintypes

        user32, kernel32, advapi32 = ctypes.windll.user32, ctypes.windll.kernel32, ctypes.windll.advapi32
        user32.WindowFromPoint.restype = wintypes.HWND
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        hwnd = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
        root = user32.GetAncestor(hwnd, 2) if hwnd else None  # GA_ROOT
        if not root:
            return False, ""
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(root, buf, 256)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(root, ctypes.byref(pid))
        process = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return False, buf.value
        try:
            token = wintypes.HANDLE()
            if not advapi32.OpenProcessToken(process, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
                return True, buf.value  # access denied to a normal process: it is elevated
            try:
                elevation = wintypes.DWORD()
                size = wintypes.DWORD()
                ok = advapi32.GetTokenInformation(
                    token, 20, ctypes.byref(elevation), ctypes.sizeof(elevation), ctypes.byref(size)
                )  # TokenElevation
                return bool(ok and elevation.value), buf.value
            finally:
                kernel32.CloseHandle(token)
        finally:
            kernel32.CloseHandle(process)
    except Exception:
        return False, ""


def _make_default_scroll_fn(
    region: Region,
    scroll_method: str,
    scroll_amount: int,
) -> tuple[Callable[..., None], type[BaseException]]:
    """Create a scroller backed by pyautogui and return its failsafe exception type.

    The returned function accepts an optional ``amount`` to override the wheel amount
    (used by adaptive scrolling).
    """
    import pyautogui

    pyautogui.FAILSAFE = True
    # pyautogui sleeps 0.1s after every call by default - that adds up quickly.
    pyautogui.PAUSE = 0
    cx = region[0] + region[2] // 2
    cy = region[1] + region[3] // 2

    def _drag_scroll() -> None:
        """Click-drag upward like a finger swipe (Android emulators ignore the wheel)."""
        top, height = region[1], region[3]
        y0 = top + int(height * 0.85)
        y1 = y0 - int(height * DRAG_RATIO)
        pyautogui.moveTo(cx, y0)
        pyautogui.mouseDown()
        steps = 20
        for i in range(1, steps + 1):
            pyautogui.moveTo(cx, y0 + (y1 - y0) * i // steps)
            time.sleep(0.012)
        # Hold still before releasing so the app does not "fling" the page further.
        time.sleep(0.2)
        pyautogui.mouseUp()

    def _scroll(amount: int | None = None) -> None:
        if scroll_method == "drag":
            _drag_scroll()
            return
        pyautogui.moveTo(cx, cy)
        if scroll_method == "wheel":
            # Many pages/apps only honour ONE notch per wheel event (and some ignore
            # huge deltas entirely), so send the amount as a burst of single notches.
            total = abs(int(amount if amount is not None else scroll_amount))
            notches = max(1, round(total / WHEEL_NOTCH))
            for i in range(notches):
                pyautogui.scroll(-WHEEL_NOTCH)
                if i + 1 < notches:
                    time.sleep(0.015)
        elif scroll_method == "pagedown":
            pyautogui.press("pagedown")
        elif scroll_method == "down":
            pyautogui.press("down", presses=max(1, scroll_amount))
        else:
            raise ValueError(f"Unsupported scroll_method: {scroll_method}")

    return _scroll, pyautogui.FailSafeException


def _esc_pressed() -> bool:
    """Return True if Esc is held down or was tapped since the last call (any window focused)."""
    if sys.platform != "win32":
        return False
    try:
        # 0x8000 = down right now, 0x0001 = pressed since the previous call (catches quick taps).
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8001)
    except Exception:
        return False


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


def load_end_marker(path: Path) -> np.ndarray:
    """Load an end-of-chapter marker screenshot as an RGB array (edges auto-trimmed)."""
    with Image.open(path) as img:
        return trim_marker_edges(np.asarray(img.convert("RGB"), dtype=np.uint8))


def trim_marker_edges(marker: np.ndarray, tol: int = 6, min_bg_ratio: float = 0.85) -> np.ndarray:
    """Strip border rows/cols that don't belong to the bar's own background.

    A hand-cropped screenshot usually catches a sliver of whatever surrounds the bar
    (end of the last panel, page edge, next card). That context differs per chapter
    and would spoil template matching, so keep only the bar itself.
    """
    h, w = marker.shape[:2]
    if h < 10 or w < 10:
        return marker
    bg = np.median(marker.reshape(-1, 3), axis=0)
    is_bg = np.all(np.abs(marker.astype(np.int16) - bg.astype(np.int16)) <= tol, axis=2)
    row_ok = is_bg.mean(axis=1) >= min_bg_ratio
    col_ok = is_bg.mean(axis=0) >= min_bg_ratio
    top, bottom, left, right = 0, h, 0, w
    while top < bottom - 1 and not row_ok[top]:
        top += 1
    while bottom - 1 > top and not row_ok[bottom - 1]:
        bottom -= 1
    while left < right - 1 and not col_ok[left]:
        left += 1
    while right - 1 > left and not col_ok[right - 1]:
        right -= 1
    # Small inset to drop anti-aliased transition pixels.
    top, left = min(top + 2, bottom - 1), min(left + 2, right - 1)
    bottom, right = max(bottom - 2, top + 1), max(right - 2, left + 1)
    trimmed = marker[top:bottom, left:right]
    if trimmed.shape[0] < h * 0.4 or trimmed.shape[1] < w * 0.4:
        return marker  # trimming went wrong; fall back to the full image
    return trimmed


def find_end_marker(
    frame: np.ndarray,
    marker: np.ndarray,
    threshold: float = 0.8,
    scales: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(23)),
) -> int | None:
    """Return the y of the marker's top edge in frame (RGB), or None if not found.

    Matching is done on half-resolution grayscale at several scales, so the marker
    still matches when the browser zoom / window width differs a bit.
    """
    work = 0.5
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame_gray = cv2.resize(frame_gray, None, fx=work, fy=work, interpolation=cv2.INTER_AREA)
    marker_gray = cv2.cvtColor(marker, cv2.COLOR_RGB2GRAY)
    fh, fw = frame_gray.shape[:2]
    best: tuple[float, int] | None = None
    for scale in scales:
        f = scale * work
        tmpl = cv2.resize(marker_gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        th, tw = tmpl.shape[:2]
        if th < 8 or tw < 8 or th > fh or tw > fw:
            continue
        if float(np.std(tmpl)) < 2.0:
            continue
        result = cv2.matchTemplate(frame_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val >= threshold and (best is None or max_val > best[0]):
            best = (float(max_val), int(max_loc[1] / work))
    return None if best is None else best[1]


def capture_scrolling_region(
    region: Region,
    output_dir: Path,
    scroll_method: str = "wheel",
    scroll_amount: int = 1200,
    interval: float = 0.15,
    delay: float = 3.0,
    max_frames: int = 500,
    stop_threshold: float = 1.5,
    stop_repeats: int = 4,
    keep_raw: bool = False,
    image_format: str = "png",
    grab_fn: Callable[[Region], np.ndarray] | None = None,
    scroll_fn: Callable[..., None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    max_wait: float = 1.5,
    warmup_frames: int = 3,
    target_advance: float = 0.75,
    adaptive: bool | None = None,
    stop_check: Callable[[], bool] | None = None,
    log_fn: Callable[[str], None] | None = print,
    end_marker: np.ndarray | None = None,
    retry_wait: float = 0.7,
) -> dict[str, Any]:
    """Auto-scroll and capture a screen region until the end of the chapter.

    Slices are trimmed and written to disk as they are captured, so memory stays flat
    regardless of chapter length. Only the first ``warmup_frames`` frames are buffered
    (to detect frozen title bars) before streaming starts.
    """
    if scroll_method not in {"wheel", "pagedown", "down", "drag"}:
        raise ValueError(f"Unsupported scroll_method: {scroll_method}")

    ext = image_format.lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError(f"Unsupported image_format: {image_format}")

    if grab_fn is None:
        enable_windows_dpi_awareness()
        grab_fn = _make_default_grab_fn()

    interrupt_types: tuple[type[BaseException], ...] = (KeyboardInterrupt,)
    # Only our own wheel scroller can be swapped for click-drag (tests pass their own).
    can_fallback_to_drag = scroll_fn is None and scroll_method == "wheel"
    if scroll_fn is None:
        enable_windows_dpi_awareness()
        scroll_fn, failsafe_exc = _make_default_scroll_fn(region, scroll_method, scroll_amount)
        interrupt_types = (KeyboardInterrupt, failsafe_exc)
        if adaptive is None:
            adaptive = scroll_method == "wheel"
        if stop_check is None:
            stop_check = _esc_pressed
    adaptive = bool(adaptive)
    if stop_check is None:
        stop_check = lambda: False  # noqa: E731

    if sleep_fn is None:
        sleep_fn = time.sleep
    raw_sleep = sleep_fn

    class _StopRequested(Exception):
        pass

    def nap(seconds: float) -> None:
        """Sleep in small slices so Esc stops the capture right away, not after the wait."""
        if seconds <= 0:
            return
        slices = max(1, int(np.ceil(seconds / 0.05)))
        for _ in range(slices):
            if stop_check():
                raise _StopRequested
            raw_sleep(seconds / slices)

    sleep_fn = nap

    def log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_frames"
    if keep_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    # Write images on a background thread so encoding never blocks scrolling.
    from concurrent.futures import ThreadPoolExecutor

    writer = ThreadPoolExecutor(max_workers=2)
    pending: list[Any] = []

    def save_async(array: np.ndarray, path: Path) -> None:
        pending.append(writer.submit(_save_rgb_array, array, path, ext))
        # Drop finished futures (re-raising any write error).
        still: list[Any] = []
        for fut in pending:
            if fut.done():
                fut.result()
            else:
                still.append(fut)
        pending[:] = still

    saved_files: list[str] = []
    overlaps: list[int] = []
    static_crop: tuple[int, int] = (0, 0)
    warmup: list[np.ndarray] = []
    streaming = False
    prev_cropped: np.ndarray | None = None
    captured = 0
    # Adaptive mode starts with a single notch and measures how far one notch moves.
    current_amount = WHEEL_NOTCH if adaptive else int(scroll_amount)

    # The newest slice is held back one step, so it can still be trimmed if the
    # end-of-chapter marker turns out to start inside it.
    held: list[Any] = []  # [array, filename] or empty
    stream = {"total": 0, "frame_top": 0}  # rows emitted so far; global row of prev frame top

    def flush_held() -> None:
        if held:
            array, filename = held
            if array.shape[0] > 0:
                save_async(np.ascontiguousarray(array), output_dir / filename)
            held.clear()

    def emit(cropped: np.ndarray, cut_at: int | None = None) -> int:
        """Trim against the previous slice and save; return measured overlap (or -1 for first).

        ``cut_at`` (row in ``cropped``) ends the chapter there: everything below it,
        including rows already emitted from earlier frames, is dropped.
        """
        nonlocal prev_cropped
        overlap = -1
        start = 0
        frame_top = 0
        if prev_cropped is not None:
            overlap = find_vertical_overlap(prev_cropped, cropped)
            overlaps.append(overlap)
            start = overlap
            frame_top = stream["frame_top"] + prev_cropped.shape[0] - overlap
        prev_cropped = cropped
        stream["frame_top"] = frame_top

        if cut_at is not None:
            end_global = frame_top + max(0, cut_at)
            excess = stream["total"] - end_global
            if excess > 0 and held:
                keep = max(0, held[0].shape[0] - excess)
                stream["total"] -= held[0].shape[0] - keep
                if keep == 0:
                    saved_files.remove(held[1])
                    held.clear()
                else:
                    held[0] = held[0][:keep]
            end = max(0, min(cut_at, cropped.shape[0]))
        else:
            end = cropped.shape[0]

        if start < end:
            flush_held()
            filename = f"{len(saved_files) + 1:04d}.{ext}"
            held[:] = [cropped[start:end], filename]
            saved_files.append(filename)
            stream["total"] += end - start
        return overlap

    def crop(frame: np.ndarray) -> np.ndarray:
        top, bot = static_crop
        return frame[top : frame.shape[0] - bot] if (top or bot) else frame

    def start_streaming() -> list[int]:
        nonlocal streaming, static_crop
        streaming = True
        _, static_crop = crop_static_vertical_margins(warmup)
        if static_crop != (0, 0):
            log(f"  Cropping fixed bars: top={static_crop[0]}px, bottom={static_crop[1]}px")
        measured = [emit(crop(f)) for f in warmup]
        warmup.clear()
        return measured

    def adapt(overlap: int, height: int) -> None:
        nonlocal current_amount
        if not adaptive or overlap < 0:
            return
        notches = max(1, round(current_amount / WHEEL_NOTCH))
        if overlap == 0:
            # No match -> we may have jumped too far; scroll less next time.
            current_amount = max(1, notches // 2) * WHEEL_NOTCH
            return
        advance = height - overlap
        if advance <= 0:
            return
        px_per_notch = advance / notches
        wanted = int((target_advance * height) // px_per_notch)
        # Grow at most 2x per step so one bad measurement cannot cause a huge jump.
        wanted = max(1, min(wanted, notches * 2, MAX_NOTCHES))
        current_amount = wanted * WHEEL_NOTCH

    def wait_until_settled() -> np.ndarray:
        """Wait for smooth-scroll/lazy-load to settle; return the settled frame."""
        if interval > 0:
            sleep_fn(interval)
        waited = max(0.0, interval)
        prev = grab_fn(region)
        while waited < max_wait:
            sleep_fn(0.08)
            waited += 0.08
            cur = grab_fn(region)
            if frames_are_similar(prev, cur, threshold=stop_threshold):
                return cur
            prev = cur
        return prev


    last_frame: np.ndarray | None = None
    unchanged_count = 0
    # With an end marker we know exactly where the chapter ends, so be extra patient
    # about frames that look unchanged (long blank gaps, images still loading).
    patience = max(stop_repeats, 8) if end_marker is not None else stop_repeats
    stopped_by_user = False
    t0 = time.monotonic()

    if stop_check is _esc_pressed:
        stop_check()  # drop an Esc tap left over from before the capture started
    try:
        if delay > 0:
            sleep_fn(delay)
        frame = grab_fn(region)
        while True:
            if last_frame is not None and frames_are_similar(last_frame, frame, threshold=stop_threshold):
                unchanged_count += 1
                if can_fallback_to_drag and unchanged_count >= 2:
                    can_fallback_to_drag = False
                    log("  Mouse wheel does not scroll this page -> switching to click-drag scrolling.")
                    scroll_fn, _ = _make_default_scroll_fn(region, "drag", scroll_amount)
                    scroll_method = "drag"
                    adaptive = False
                    unchanged_count = 0
                if unchanged_count >= patience:
                    log("  Page stopped scrolling -> assuming end of chapter.")
                    break
                if adaptive:
                    # Some apps (e.g. Android emulators) ignore tiny wheel scrolls, so
                    # retrying the same amount would stay stuck forever: scroll more.
                    notches = max(1, round(current_amount / WHEEL_NOTCH))
                    current_amount = min(notches * 2, MAX_NOTCHES) * WHEEL_NOTCH
                log(
                    f"  Page unchanged, retrying scroll ({unchanged_count}/{patience})"
                    + (f" with {current_amount // WHEEL_NOTCH} notches" if adaptive else "")
                    + "..."
                )
                if retry_wait > 0:
                    sleep_fn(retry_wait)
            else:
                unchanged_count = 0
                captured += 1
                last_frame = frame
                if keep_raw:
                    save_async(frame.copy(), raw_dir / f"frame_{captured:04d}.{ext}")

                marker_y = find_end_marker(frame, end_marker) if end_marker is not None else None
                if marker_y is not None:
                    if not streaming:
                        start_streaming()
                    emit(crop(frame), cut_at=marker_y - static_crop[0])
                    log(f"  End-of-chapter marker found (y={marker_y}) -> stopping. Saved {len(saved_files)} slices.")
                    break

                if not streaming:
                    if adaptive and warmup:
                        adapt(find_vertical_overlap(warmup[-1], frame), frame.shape[0])
                    warmup.append(frame)
                    if len(warmup) >= warmup_frames:
                        start_streaming()
                else:
                    cropped = crop(frame)
                    ov = emit(cropped)
                    adapt(ov, cropped.shape[0])

                log(
                    f"  Frame {captured:3d} | saved {len(saved_files):3d} slices"
                    + (f" | scroll {current_amount // WHEEL_NOTCH} notches" if adaptive else "")
                )

            if captured >= max_frames:
                log(f"  Reached max frames ({max_frames}), stopping.")
                break
            if stop_check():
                stopped_by_user = True
                break

            if adaptive:
                scroll_fn(current_amount)
            else:
                scroll_fn()
            frame = wait_until_settled()
            if stop_check():
                stopped_by_user = True
                break
    except (_StopRequested, *interrupt_types):
        stopped_by_user = True

    if stopped_by_user:
        log("  Capture stopped by user.")

    if not streaming and warmup:
        start_streaming()
    flush_held()

    for fut in pending:
        fut.result()
    writer.shutdown(wait=True)

    if captured == 0:
        raise RuntimeError("No frames were captured.")

    manifest: dict[str, Any] = {
        "region": list(region),
        "captured_frames": captured,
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
    log(f"  Capture time: {time.monotonic() - t0:.1f}s")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Step 1."""
    parser = argparse.ArgumentParser(
        description="Step 1: Auto-scroll capture a reading region and trim overlapping frames."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("result/chap01/step1"),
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
        choices=["wheel", "pagedown", "down", "drag"],
        default="wheel",
        help="How to scroll between screenshots (drag = click-drag like a finger swipe; "
        "wheel falls back to drag automatically when the page ignores the wheel).",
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
        default=0.15,
        help="Minimum seconds to wait after scrolling (then waits until the screen stops moving).",
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=1.5,
        help="Maximum seconds to wait for the page to settle after each scroll.",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable auto-tuning of the wheel scroll amount.",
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
        default=500,
        help="Maximum number of unique frames to capture.",
    )
    parser.add_argument(
        "--stop-repeats",
        type=int,
        default=4,
        help="Stop after this many consecutive unchanged frames (retries scrolling in between).",
    )
    parser.add_argument(
        "--end-marker",
        type=Path,
        default=None,
        metavar="IMAGE",
        help="Screenshot of the end-of-chapter bar; capture stops (and cuts) when it appears.",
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
        default=Path("result/chap01/step2"),
        help="Output directory for Step 2 panels when --run-step2 is set.",
    )
    parser.add_argument(
        "--select-mode",
        choices=["drag", "cursor"],
        default="drag",
        help="How to pick the region when --region is omitted: 'drag' a rectangle on screen, "
        "or 'cursor' (hover two corners and press Enter).",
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
        region: Region
        if args.region is not None:
            region = tuple(args.region)  # type: ignore[assignment]
        elif args.select_mode == "drag":
            try:
                region = select_region_drag()
            except KeyboardInterrupt:
                print("Region selection cancelled.")
                return 1
            except Exception as exc:  # e.g. tkinter unavailable
                print(f"Could not open the drag-select overlay ({exc}); falling back to cursor mode.")
                region = select_region_interactive()
        else:
            region = select_region_interactive()

        if not is_running_as_admin():
            cx, cy = region[0] + region[2] // 2, region[1] + region[3] // 2
            elevated, title = window_needs_admin(cx, cy)
            if elevated:
                print(
                    f"[ERROR] The window under the capture area ({title or 'unknown'}) runs as administrator.
"
                    "        Windows blocks scrolling it from a normal console, so the capture would stay on one page.
"
                    "        Close this window and start run.bat with right-click > 'Run as administrator'."
                )
                return 2

        end_marker = None
        if args.end_marker is not None:
            if args.end_marker.exists():
                end_marker = load_end_marker(args.end_marker)
                print(f"Will stop at end-of-chapter marker: {args.end_marker}")
            else:
                print(f"[!] {args.end_marker} not found, end-of-chapter detection disabled.")

        if args.delay > 0:
            print(
                f"Starting capture in {args.delay:.1f}s... "
                "(Press Esc, or move the mouse to the top-left corner (0,0) to stop early)"
            )

        manifest = capture_scrolling_region(
            region=region,
            output_dir=args.output,
            scroll_method=args.scroll_method,
            scroll_amount=args.scroll_amount,
            interval=args.interval,
            max_wait=args.max_wait,
            adaptive=False if args.no_adaptive else None,
            delay=args.delay,
            max_frames=args.max_frames,
            stop_repeats=args.stop_repeats,
            end_marker=end_marker,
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
