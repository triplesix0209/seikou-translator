"""Step 5: typeset the reviewed translations into the cleaned panels."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from seikou_translator.step2_panels import _save_rgb_array
from seikou_translator.ui import bind_recenter, place_centered

OVERRIDES_FILE = "overrides.json"
STYLE_FILE = "style.json"
FREE_TEXTS_FILE = "free_texts.json"
DEFAULT_LINE_SPACING = 1.18  # line height = font size x this
VIETNAMESE_SAMPLE = "ạỡừẫđ"
# Default comic lettering font (mixed case, clear "?" / "!", Vietnamese glyphs), looked up by file
# name in the system / per-user font folders.
DEFAULT_FONT_FILES = ["000 CCVictorySpeechLower Regular.ttf"]
FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/seguisb.ttf"),  # Segoe UI Semibold
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
]

Entry = dict[str, Any]


def find_font(explicit: Path | None = None, fonts_dir: Path = Path("assets/fonts")) -> Path:
    """--font, else the first font in assets/fonts, else the default comic font (000 CCVictorySpeechLower)
    if installed, else a Windows font with Vietnamese glyphs."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Font not found: {explicit}")
        return explicit
    if fonts_dir.is_dir():
        for pattern in ("*.ttf", "*.otf", "*.ttc"):
            found = sorted(fonts_dir.glob(pattern))
            if found:
                return found[0]
    for directory in font_dirs():
        for name in DEFAULT_FONT_FILES:
            if (directory / name).exists():
                return directory / name
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No usable font found - put a .ttf file in assets/fonts or pass --font.")


def font_dirs() -> list[Path]:
    """Windows system fonts, per-user installed fonts, and the project's assets/fonts."""
    import os

    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs.append(Path("assets/fonts"))
    return [d for d in dirs if d.is_dir()]


def supports_vietnamese(path: Path) -> bool:
    """True if the font has real glyphs for Vietnamese letters (not the .notdef box)."""
    try:
        font = ImageFont.truetype(str(path), 24)
        notdef = font.getmask("\U0010FFFD")
        missing = (notdef.size, bytes(notdef))
        return all(
            (m.size, bytes(m)) != missing for m in (font.getmask(ch) for ch in VIETNAMESE_SAMPLE)
        )
    except Exception:  # noqa: BLE001 - broken / unsupported font files
        return False


def font_display_name(path: str) -> str:
    try:
        family, style = ImageFont.truetype(path, 12).getname()
        return f"{family} {style}".strip() if style and style.lower() != "regular" else str(family)
    except Exception:  # noqa: BLE001
        return Path(path).name


@lru_cache(maxsize=1)
def list_vietnamese_fonts() -> tuple[tuple[str, str], ...]:
    """(display name, path) of every installed font that can render Vietnamese, sorted by name."""
    found: dict[str, str] = {}
    for directory in font_dirs():
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in (".ttf", ".otf", ".ttc") or not supports_vietnamese(path):
                continue
            name = font_display_name(str(path))
            if name in found and found[name] != str(path):
                name = f"{name} ({path.name})"
            found[name] = str(path)
    return tuple(sorted(found.items(), key=lambda item: item[0].lower()))


def panel_font(style: dict[str, Any], panel_name: str) -> str:
    """Font for one panel: its own font if set (style["panel_fonts"]), else the global font."""
    own = (style.get("panel_fonts") or {}).get(panel_name)
    return own if own and Path(own).exists() else style["font"]


def load_style(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_style(path: Path, style: dict[str, Any]) -> None:
    path.write_text(json.dumps(style, indent=2, ensure_ascii=False), encoding="utf-8")


@lru_cache(maxsize=256)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


@dataclass
class Layout:
    size: int
    lines: list[str]
    center: tuple[float, float]  # block centre in image coordinates
    line_height: float
    overflow: bool = False
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h of the text block


@dataclass
class Override:
    size: int | None = None
    dx: int = 0
    dy: int = 0
    line_spacing: float | None = None
    width: int | None = None  # manual text box size (image px); None = fit the bubble shape
    height: int | None = None
    rotation: float = 0.0  # degrees, positive = clockwise
    color: str | None = None  # "#rrggbb"; None = automatic color

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"dx": self.dx, "dy": self.dy}
        if self.size is not None:
            data["size"] = self.size
        if self.line_spacing is not None:
            data["line_spacing"] = round(self.line_spacing, 2)
        if self.width is not None and self.height is not None:
            data["width"], data["height"] = int(self.width), int(self.height)
        if self.rotation:
            data["rotation"] = round(float(self.rotation), 1)
        if self.color:
            data["color"] = self.color
        return data

    def is_default(self) -> bool:
        return (
            self.size is None and not self.dx and not self.dy and self.line_spacing is None
            and self.width is None and self.height is None and not self.rotation
            and self.color is None
        )


def rgb_to_hex(color: tuple[int, int, int] | list[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in color[:3]))


def hex_to_rgb(value: Any) -> tuple[int, int, int] | None:
    """Parse '#rgb', '#rrggbb' or [r, g, b] into an RGB tuple."""
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return tuple(max(0, min(255, int(v))) for v in value[:3])  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if not isinstance(value, str):
        return None
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return None
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        return None


def normalize_color(value: Any) -> str | None:
    rgb = hex_to_rgb(value)
    return rgb_to_hex(rgb) if rgb else None


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str]:
    """Greedy word wrap; words longer than the width are split by characters."""
    lines: list[str] = []
    for paragraph in text.replace("\r", "").split("\n"):
        words = paragraph.split()
        if not words:
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if font.getlength(candidate) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
            while font.getlength(current) > max_width and len(current) > 1:
                # Split an over-long word.
                cut = len(current)
                while cut > 1 and font.getlength(current[:cut]) > max_width:
                    cut -= 1
                lines.append(current[:cut])
                current = current[cut:]
        if current:
            lines.append(current)
    return lines


def region_mask(entry: Entry, shape: tuple[int, int]) -> np.ndarray:
    """Area available for text: the bubble polygon (or the text box for free text)."""
    mask = np.zeros(shape, dtype=np.uint8)
    poly = entry.get("polygon") or []
    if entry.get("type") == "free":
        x, y, w, h = entry.get("bbox") or (0, 0, 0, 0)
        cv2.rectangle(mask, (int(x), int(y)), (int(x + w), int(y + h)), 1, -1)
    elif entry.get("type") in ("bubble", "box") and len(poly) >= 3:
        cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], 1)
    else:
        x, y, w, h = entry.get("text_bbox") or entry.get("bbox") or (0, 0, 0, 0)
        pad_x, pad_y = int(w * 0.25), int(h * 0.25)
        cv2.rectangle(mask, (x - pad_x, y - pad_y), (x + w + pad_x, y + h + pad_y), 1, -1)
    return mask


def layout_text(
    text: str,
    mask: np.ndarray,
    font_path: str,
    override: Override | None = None,
    max_size: int = 44,
    min_size: int = 11,
    margin_ratio: float = 0.08,
    line_spacing: float = DEFAULT_LINE_SPACING,
) -> Layout:
    """Find the largest font size whose wrapped lines all fit inside the (eroded) mask."""
    if override is not None and override.line_spacing is not None:
        line_spacing = override.line_spacing
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return Layout(min_size, [text], (0.0, 0.0), min_size * 1.2, overflow=True)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    margin = max(3, int(min(bw, bh) * margin_ratio))
    inner = cv2.erode(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    if inner.sum() < 0.15 * mask.sum():
        inner = mask
    # Centre on the deepest point (centre of the largest inscribed circle): ignores tails.
    dist = cv2.distanceTransform(inner, cv2.DIST_L2, 5)
    _, _, _, (cx, cy) = cv2.minMaxLoc(dist)
    # Horizontal run of the mask through the deepest point; centre the text on that run.
    run_l, run_r = cx, cx
    while run_l > 0 and inner[cy, run_l - 1]:
        run_l -= 1
    while run_r < inner.shape[1] - 1 and inner[cy, run_r + 1]:
        run_r += 1
    row_width = float(run_r - run_l + 1)
    cx = (run_l + run_r) / 2.0
    # Same vertically through the new centre column.
    col = int(round(cx))
    run_t, run_b = cy, cy
    while run_t > 0 and inner[run_t - 1, col]:
        run_t -= 1
    while run_b < inner.shape[0] - 1 and inner[run_b + 1, col]:
        run_b += 1
    cy = (run_t + run_b) / 2.0
    integral = cv2.integral(inner)

    def rect_inside(rx0: float, ry0: float, rx1: float, ry1: float) -> bool:
        ix0, iy0 = int(np.floor(rx0)), int(np.floor(ry0))
        ix1, iy1 = int(np.ceil(rx1)), int(np.ceil(ry1))
        h, w = inner.shape
        if ix0 < 0 or iy0 < 0 or ix1 > w or iy1 > h or ix1 <= ix0 or iy1 <= iy0:
            return False
        total = integral[iy1, ix1] - integral[iy0, ix1] - integral[iy1, ix0] + integral[iy0, ix0]
        return total >= (ix1 - ix0) * (iy1 - iy0)

    def try_size(size: int, width_fracs: tuple[float, ...]) -> Layout | None:
        font = _font(font_path, size)
        line_h = size * line_spacing
        for frac in width_fracs:
            lines = wrap_text(text, font, row_width * frac)
            if not lines:
                return None
            block_h = line_h * len(lines)
            top = cy - block_h / 2
            ok = True
            widest = 0.0
            for i, line in enumerate(lines):
                lw = font.getlength(line)
                widest = max(widest, lw)
                ly0 = top + i * line_h
                if not rect_inside(cx - lw / 2, ly0, cx + lw / 2, ly0 + line_h):
                    ok = False
                    break
            if ok:
                box = (int(cx - widest / 2), int(top), int(widest), int(block_h))
                return Layout(size, lines, (float(cx), float(cy)), line_h, box=box)
        return None

    if override is not None and override.width and override.height:
        return _layout_in_box(text, font_path, override, (float(cx), float(cy)), line_spacing, min_size, max_size)

    fracs = (1.0, 0.92, 0.84, 0.76, 0.68, 0.6)
    result: Layout | None = None
    if override is not None and override.size is not None:
        result = try_size(override.size, fracs)
        if result is None:  # forced size does not fit: keep it anyway
            font = _font(font_path, override.size)
            lines = wrap_text(text, font, row_width)
            lh = override.size * line_spacing
            result = Layout(override.size, lines, (float(cx), float(cy)), lh, overflow=True)
    else:
        top_size = int(max(min_size, min(max_size, bh / 2.2)))
        for size in range(top_size, min_size - 1, -1):
            result = try_size(size, fracs)
            if result is not None:
                break
        if result is None:
            font = _font(font_path, min_size)
            lines = wrap_text(text, font, row_width)
            lh = min_size * line_spacing
            result = Layout(min_size, lines, (float(cx), float(cy)), lh, overflow=True)

    if result.box == (0, 0, 0, 0):
        font = _font(font_path, result.size)
        widest = max((font.getlength(t) for t in result.lines), default=0.0)
        bh_text = result.line_height * len(result.lines)
        result.box = (int(result.center[0] - widest / 2), int(result.center[1] - bh_text / 2), int(widest), int(bh_text))
    if override is not None and (override.dx or override.dy):
        result.center = (result.center[0] + override.dx, result.center[1] + override.dy)
        x, y, w, h = result.box
        result.box = (x + override.dx, y + override.dy, w, h)
    return result


def _layout_in_box(
    text: str,
    font_path: str,
    override: Override,
    auto_center: tuple[float, float],
    line_spacing: float,
    min_size: int,
    max_size: int,
) -> Layout:
    """Lay text out in the user-sized box (centred on the auto centre + offset).

    Lines wrap at the box width; the font is the largest size whose block fits the box,
    or the manual size if one is set (then ``overflow`` tells whether it fits).
    """
    bw, bh = max(10, int(override.width or 10)), max(10, int(override.height or 10))
    cx, cy = auto_center[0] + override.dx, auto_center[1] + override.dy
    box = (int(round(cx - bw / 2)), int(round(cy - bh / 2)), bw, bh)

    def fits(size: int) -> tuple[list[str], bool]:
        font = _font(font_path, size)
        lines = wrap_text(text, font, bw)
        widest = max((font.getlength(t) for t in lines), default=0.0)
        return lines, widest <= bw and size * line_spacing * len(lines) <= bh

    if override.size is not None:
        lines, ok = fits(override.size)
        return Layout(override.size, lines, (cx, cy), override.size * line_spacing, overflow=not ok, box=box)
    for size in range(max(min_size, min(max_size * 2, int(bh / line_spacing))), min_size - 1, -1):
        lines, ok = fits(size)
        if ok:
            return Layout(size, lines, (cx, cy), size * line_spacing, box=box)
    lines, _ = fits(min_size)
    return Layout(min_size, lines, (cx, cy), min_size * line_spacing, overflow=True, box=box)


def _relative_luminance(rgb: Any) -> float:
    def channel(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(float(v)) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: Any, b: Any) -> float:
    """WCAG contrast ratio between two RGB colors (1 = same, 21 = black on white)."""
    la, lb = _relative_luminance(a), _relative_luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


MIN_TEXT_CONTRAST = 3.0


def _text_colors(
    entry: Entry,
    override: Override | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int] | None, int]:
    """Lettering color for a region: custom color, else the original/automatic one."""
    custom = hex_to_rgb(override.color) if override is not None and override.color else None
    fill = entry.get("fill_color")
    if entry.get("type") in ("bubble", "box") and fill:
        if custom:
            return custom, None, 0
        original = entry.get("text_color")
        if original and contrast_ratio(original, fill) >= MIN_TEXT_CONTRAST:
            return (int(original[0]), int(original[1]), int(original[2])), None, 0
        lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
        return ((0, 0, 0), None, 0) if lum >= 128 else ((255, 255, 255), None, 0)
    if custom:  # text on artwork / free text: outline in the contrasting color
        outline = (0, 0, 0) if _relative_luminance(custom) > 0.45 else (255, 255, 255)
        return custom, outline, 3
    return (0, 0, 0), (255, 255, 255), 3  # text on artwork: black with a white outline


def fill_missing_text_colors(doc: dict[str, Any], original_dir: Path | None) -> None:
    """Older Step 3 output has no text_color: measure it from the original (Step 2) panels."""
    from seikou_translator.step3_clean import estimate_text_color

    if original_dir is None or not original_dir.is_dir():
        return
    for panel in doc.get("panels", []):
        todo = [
            b for b in panel.get("bubbles", [])
            if b.get("fill_color") and b.get("type") in ("bubble", "box") and "text_color" not in b
        ]
        path = original_dir / str(panel.get("source", panel.get("filename", "")))
        if not todo or not path.is_file():
            continue
        with Image.open(path) as img:
            original = np.asarray(img.convert("RGB"), dtype=np.uint8)
        for b in todo:
            rects = []
            for ln in b.get("lines", []):
                pts = np.asarray(ln.get("polygon") or [], dtype=np.int32)
                if pts.size:
                    rects.append((int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())))
            color = estimate_text_color(original, rects, b["fill_color"]) if rects else None
            b["text_color"] = list(color) if color else None


def _rotate_point(x: float, y: float, cx: float, cy: float, angle: float) -> tuple[float, float]:
    """Rotate (x, y) around (cx, cy) by ``angle`` degrees (positive = clockwise on screen)."""
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def _draw_rotated_block(
    pil: Image.Image,
    layout: Layout,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    stroke: tuple[int, int, int] | None,
    stroke_w: int,
    rotation: float,
) -> None:
    """Draw the whole wrapped block on a transparent layer, rotate it, paste at the centre."""
    pad = max(6, int(layout.size * 0.3), int(stroke_w) + 2)
    widest = max((font.getlength(line) for line in layout.lines), default=0.0)
    block_w = max(1, int(math.ceil(widest)) + 2 * pad + 2 * stroke_w)
    block_h = max(1, int(math.ceil(layout.line_height * len(layout.lines))) + 2 * pad + 2 * stroke_w)
    block = Image.new("RGBA", (block_w, block_h), (0, 0, 0, 0))
    block_draw = ImageDraw.Draw(block)
    for i, line in enumerate(layout.lines):
        y = pad + i * layout.line_height + layout.line_height / 2
        block_draw.text(
            (block_w / 2, y), line, font=font, fill=color, anchor="mm",
            stroke_width=stroke_w, stroke_fill=stroke,
        )
    # Pillow rotates counter-clockwise for positive angles; ours are clockwise.
    rotated = block.rotate(-rotation, resample=Image.BICUBIC, expand=True)
    cx, cy = layout.center
    pil.paste(rotated, (int(round(cx - rotated.width / 2)), int(round(cy - rotated.height / 2))), rotated)


def render_panel(
    image: np.ndarray,
    entries: list[Entry],
    font_path: str,
    overrides: dict[str, Override] | None = None,
    line_spacing: float = DEFAULT_LINE_SPACING,
) -> tuple[np.ndarray, dict[str, Layout]]:
    """Draw every translated entry onto a copy of the cleaned panel."""
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    layouts: dict[str, Layout] = {}
    for entry in entries:
        text = str(entry.get("translation", "")).strip()
        if not text:
            continue
        override = (overrides or {}).get(entry["id"])
        mask = region_mask(entry, image.shape[:2])
        layout = layout_text(text, mask, font_path, override, line_spacing=line_spacing)
        layouts[entry["id"]] = layout
        font = _font(font_path, layout.size)
        color, stroke, stroke_w = _text_colors(entry, override)
        rotation = float(override.rotation) if override is not None else 0.0
        if abs(rotation) > 0.01:
            _draw_rotated_block(pil, layout, font, color, stroke, stroke_w, rotation)
            continue
        cx, cy = layout.center
        top = cy - layout.line_height * len(layout.lines) / 2
        for i, line in enumerate(layout.lines):
            y = top + i * layout.line_height + layout.line_height / 2
            draw.text(
                (cx, y), line, font=font, fill=color, anchor="mm",
                stroke_width=stroke_w, stroke_fill=stroke,
            )
    return np.asarray(pil), layouts


# --------------------------------------------------------------------------- #
# Document helpers
# --------------------------------------------------------------------------- #


def translated_entries(panel: dict[str, Any]) -> list[Entry]:
    return [
        b for b in panel.get("bubbles", [])
        if b.get("erased", True) and str(b.get("translation", "")).strip()
    ]


def free_entry(
    panel_name: str,
    index: int,
    text: str,
    bbox: list[int] | tuple[int, int, int, int],
    entry_id: str | None = None,
) -> Entry:
    """A text block typed by the user in the Step 5 window (not tied to a speech bubble)."""
    x, y, w, h = (int(v) for v in bbox)
    w, h = max(1, w), max(1, h)
    return {
        "id": entry_id or f"free_{Path(panel_name).stem}_{index:02d}",
        "type": "free",
        "text": "",
        "translation": str(text),
        "erased": True,
        "free": True,
        "bbox": [x, y, w, h],
        "polygon": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
    }


def load_free_texts(path: Path) -> dict[str, list[Entry]]:
    """Load free text added in Step 5: {panel filename: [{id, text, bbox}, ...]}."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, list[Entry]] = {}
    for panel_name, items in raw.items():
        entries: list[Entry] = []
        for i, item in enumerate(items or [], start=1):
            if not isinstance(item, dict):
                continue
            try:
                bbox = [int(v) for v in (item.get("bbox") or [0, 0, 0, 0])[:4]]
            except (TypeError, ValueError):
                continue
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                continue
            entries.append(
                free_entry(
                    str(panel_name), i, str(item.get("text", "")), bbox,
                    str(item.get("id") or "") or None,
                )
            )
        if entries:
            result[str(panel_name)] = entries
    return result


def save_free_texts(path: Path, jobs: list[PanelJob]) -> None:
    """Persist the free texts (content + insertion box) next to the other Step 5 settings."""
    data: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        items = [
            {
                "id": entry["id"],
                "text": str(entry.get("translation", "")),
                "bbox": [int(v) for v in (entry.get("bbox") or [0, 0, 0, 0])],
            }
            for entry in job.entries if entry.get("type") == "free"
        ]
        if items:
            data[job.name] = items
    path.parent.mkdir(parents=True, exist_ok=True)
    if data or path.exists():
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def translation_snapshot(doc: dict[str, Any]) -> dict[str, str]:
    """Map region id -> translation, to tell which texts were edited in the review window."""
    return {
        str(b.get("id")): str(b.get("translation", ""))
        for p in doc.get("panels", []) for b in p.get("bubbles", [])
    }


def save_translations(doc: dict[str, Any], step4_dir: Path) -> None:
    """Write edited translations back to Step 4 (translations.json + script.txt)."""
    from seikou_translator.step4_translate import write_outputs as write_step4

    for panel in doc.get("panels", []):
        for b in panel.get("bubbles", []):
            if isinstance(b.get("translation"), str):
                b["translation"] = b["translation"].strip()
    write_step4(doc, step4_dir)


def load_overrides(path: Path) -> dict[str, Override]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        k: Override(
            size=v.get("size"), dx=int(v.get("dx", 0)), dy=int(v.get("dy", 0)),
            line_spacing=v.get("line_spacing"), width=v.get("width"), height=v.get("height"),
            rotation=float(v.get("rotation", 0) or 0), color=normalize_color(v.get("color")),
        )
        for k, v in data.items()
    }


def save_overrides(path: Path, overrides: dict[str, Override]) -> None:
    data = {k: v.to_json() for k, v in overrides.items() if not v.is_default()}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class PanelJob:
    name: str  # output filename
    image: np.ndarray  # cleaned panel
    entries: list[Entry] = field(default_factory=list)


def load_jobs(
    doc: dict[str, Any],
    cleaned_dir: Path,
    free_texts: dict[str, list[Entry]] | None = None,
) -> list[PanelJob]:
    jobs = []
    for panel in doc.get("panels", []):
        with Image.open(cleaned_dir / panel["filename"]) as img:
            image = np.asarray(img.convert("RGB"), dtype=np.uint8)
        entries = translated_entries(panel)
        entries += list((free_texts or {}).get(panel["filename"], []))
        jobs.append(PanelJob(panel["filename"], image, entries))
    return jobs


# --------------------------------------------------------------------------- #
# Review window
# --------------------------------------------------------------------------- #


HANDLE = 5  # half size of a resize handle (screen px)
MIN_BOX = 20  # smallest text box (image px)
HANDLE_CURSORS = {
    "nw": "size_nw_se", "se": "size_nw_se", "ne": "size_ne_sw", "sw": "size_ne_sw",
    "n": "sb_v_double_arrow", "s": "sb_v_double_arrow", "e": "sb_h_double_arrow", "w": "sb_h_double_arrow",
}


def handle_points(box: tuple[float, float, float, float]) -> dict[str, tuple[float, float]]:
    """Positions of the 8 resize handles (corners + edge midpoints) of an x, y, w, h box."""
    x, y, w, h = box
    mx, my = x + w / 2, y + h / 2
    return {
        "nw": (x, y), "n": (mx, y), "ne": (x + w, y), "e": (x + w, my),
        "se": (x + w, y + h), "s": (mx, y + h), "sw": (x, y + h), "w": (x, my),
    }


def review_layout_gui(
    jobs: list[PanelJob],
    style: dict[str, Any],
    overrides: dict[str, Override],
    max_display_width: int = 760,
) -> bool:
    """Adjust font (style["font"]), size (+/-, wheel+Ctrl) and position (drag). False = cancelled."""
    import tkinter as tk
    from tkinter import colorchooser, filedialog, simpledialog, ttk
    from PIL import ImageTk

    pages = [j for j in jobs if j.entries]
    if not pages:
        return True

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1220x920")
    state: dict[str, Any] = {"page": 0, "photo": None, "ok": False, "sel": None, "drag": None,
                             "layouts": {}, "scale": 1.0, "boxes": True, "updating_rotation": False}

    tk.Label(
        root,
        text="Click a text = select   |   drag = move   |   drag yellow handles = resize box   |   +/- or Ctrl+wheel = font size   |   [ / ] = line height   |   Q / W = rotate   |   C = text color   |   R = reset   |   "
        "B = show/hide boxes   |   T = add free text   |   Del = delete free text   |   Left/Right = panel   |   Ctrl+S = save   |   Esc = cancel",
        bg="#222", fg="#ddd", font=("Segoe UI", 10),
    ).pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    left = tk.Frame(body, bg="#222")
    left.pack(side="left", fill="both", expand=True)
    canvas = tk.Canvas(left, bg="#111", highlightthickness=0, cursor="fleur")
    vbar = tk.Scrollbar(left, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vbar.set)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    right = tk.Frame(body, bg="#222", width=380)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    # ---- font chooser (fonts installed on this computer + assets/fonts) ----
    font_box = tk.Frame(right, bg="#222")
    font_box.pack(side="top", fill="x", padx=8, pady=(8, 0))
    tk.Label(font_box, text="Font (type to filter):", bg="#222", fg="#ddd", font=("Segoe UI", 10)).pack(anchor="w")
    fonts = list(list_vietnamese_fonts())
    font_names = [name for name, _ in fonts]
    font_by_name = dict(fonts)
    style.setdefault("panel_fonts", {})
    font_var = tk.StringVar(value=font_display_name(style["font"]))
    combo = ttk.Combobox(font_box, textvariable=font_var, values=font_names, height=25)
    combo.pack(fill="x", pady=2)
    scope_var = tk.StringVar(value="all")
    scope_row = tk.Frame(font_box, bg="#222")
    scope_row.pack(fill="x")
    tk.Label(scope_row, text="Apply to:", bg="#222", fg="#ddd", font=("Segoe UI", 9)).pack(side="left")
    for value, label in (("all", "All panels"), ("panel", "This panel only")):
        tk.Radiobutton(
            scope_row, text=label, value=value, variable=scope_var, bg="#222", fg="#ddd",
            selectcolor="#333", activebackground="#333", activeforeground="#fff", font=("Segoe UI", 9),
        ).pack(side="left", padx=2)
    # File name on its own line (can be long), buttons on the next line so they never get squeezed.
    font_file_label = tk.Label(
        font_box, bg="#222", fg="#888", font=("Segoe UI", 8), anchor="w", justify="left", wraplength=360
    )
    font_file_label.pack(fill="x")
    font_row = tk.Frame(font_box, bg="#222")
    font_row.pack(fill="x", pady=(2, 0))

    def refresh_font_box() -> None:
        """Show the font the current panel actually uses."""
        name = pages[state["page"]].name
        path = panel_font(style, name)
        own = name in style["panel_fonts"]
        font_var.set(font_display_name(path))
        font_file_label.configure(
            text=f"{Path(path).name}  " + ("(this panel's own font)" if own else "(global font)"),
            fg="#ffb347" if own else "#888",
        )
        use_global_btn.configure(state="normal" if own else "disabled")

    def set_font(path: str) -> None:
        if scope_var.get() == "panel":
            style["panel_fonts"][pages[state["page"]].name] = path
        else:
            style["font"] = path
        render()

    def use_global_font() -> None:
        style["panel_fonts"].pop(pages[state["page"]].name, None)
        render()

    def on_font_selected(_e: Any = None) -> None:
        path = font_by_name.get(font_var.get())
        if path:
            set_font(path)
            canvas.focus_set()

    def on_font_typed(event: Any) -> None:
        if event.keysym in ("Up", "Down", "Return", "Escape", "Tab"):
            return
        query = font_var.get().lower()
        combo.configure(values=[n for n in font_names if query in n.lower()] or font_names)

    def browse_font() -> None:
        path = filedialog.askopenfilename(
            title="Choose a font file",
            filetypes=[("Font files", "*.ttf *.otf *.ttc"), ("All files", "*.*")],
            initialdir=str(Path(panel_font(style, pages[state["page"]].name)).parent),
        )
        if path:
            set_font(path)

    combo.bind("<<ComboboxSelected>>", on_font_selected)
    combo.bind("<Return>", on_font_selected)
    combo.bind("<KeyRelease>", on_font_typed)
    use_global_btn = tk.Button(font_row, text="Use global font", command=use_global_font, font=("Segoe UI", 8))
    use_global_btn.pack(side="left", padx=(4, 0))

    lh_row = tk.Frame(font_box, bg="#222")
    lh_row.pack(fill="x", pady=(6, 0))
    tk.Label(lh_row, text="Line height (all texts):", bg="#222", fg="#ddd", font=("Segoe UI", 10)).pack(side="left")
    style.setdefault("line_spacing", DEFAULT_LINE_SPACING)
    lh_var = tk.StringVar(value=f"{float(style['line_spacing']):.2f}")

    def on_global_lh(*_a: Any) -> None:
        try:
            value = round(float(lh_var.get()), 2)
        except ValueError:
            return
        if 0.6 <= value <= 3.0 and value != style.get("line_spacing"):
            style["line_spacing"] = value
            render()

    tk.Spinbox(
        lh_row, from_=0.6, to=3.0, increment=0.05, format="%.2f", width=6,
        textvariable=lh_var, command=on_global_lh,
    ).pack(side="left", padx=6)
    lh_var.trace_add("write", on_global_lh)

    # ---- rotation of the selected text block (positive = clockwise) ----
    rot_row = tk.Frame(font_box, bg="#222")
    rot_row.pack(fill="x", pady=(6, 0))
    tk.Label(rot_row, text="Rotation:", bg="#222", fg="#ddd", font=("Segoe UI", 10)).pack(side="left")
    rotation_var = tk.StringVar(value="0")
    rotation_spin = tk.Spinbox(
        rot_row, from_=-180, to=180, increment=5, format="%.0f", width=5,
        textvariable=rotation_var,
    )
    rotation_spin.pack(side="left", padx=6)
    tk.Label(rot_row, text="°", bg="#222", fg="#ddd", font=("Segoe UI", 10)).pack(side="left")
    rotation_buttons: list[tk.Button] = []

    def normalize_angle(value: float) -> float:
        return round((value + 180.0) % 360.0 - 180.0, 1)

    def current_rotation() -> float:
        ov = overrides.get(state["sel"]) if state["sel"] else None
        return float(ov.rotation) if ov else 0.0

    def sync_rotation_control(angle: float | None = None, enabled: bool | None = None) -> None:
        if angle is None:
            angle = current_rotation()
        if enabled is None:
            enabled = bool(state["sel"])
        state["updating_rotation"] = True
        rotation_var.set(f"{angle:g}")
        state["updating_rotation"] = False
        rotation_spin.configure(state="normal" if enabled else "disabled")
        for button in rotation_buttons:
            button.configure(state="normal" if enabled else "disabled")

    def on_rotation_changed(*_args: Any) -> None:
        if state.get("updating_rotation") or not state["sel"]:
            return
        try:
            value = normalize_angle(float(rotation_var.get()))
        except ValueError:
            return
        ov = overrides.setdefault(state["sel"], Override())
        if abs(ov.rotation - value) < 0.05:
            return
        ov.rotation = value
        render()

    def rotate_by(delta: float) -> None:
        if not state["sel"]:
            return
        ov = overrides.setdefault(state["sel"], Override())
        ov.rotation = normalize_angle(ov.rotation + delta)
        sync_rotation_control(ov.rotation, True)
        render()

    def reset_rotation() -> None:
        if not state["sel"]:
            return
        ov = overrides.get(state["sel"])
        if ov is not None:
            ov.rotation = 0.0
        sync_rotation_control(0.0, True)
        render()

    for label, delta in (("-15", -15.0), ("+15", 15.0)):
        button = tk.Button(
            rot_row, text=label, command=lambda d=delta: rotate_by(d), font=("Segoe UI", 8),
            state="disabled",
        )
        button.pack(side="left", padx=1)
        rotation_buttons.append(button)
    zero_button = tk.Button(
        rot_row, text="0°", command=reset_rotation, font=("Segoe UI", 8), state="disabled"
    )
    zero_button.pack(side="left", padx=(8, 1))
    rotation_buttons.append(zero_button)
    rotation_var.trace_add("write", on_rotation_changed)
    rotation_spin.bind("<FocusOut>", lambda _e: sync_rotation_control())

    # ---- text color of the selected text block ----
    def selected_entry() -> Entry | None:
        return next((e for e in page().entries if e["id"] == state["sel"]), None)

    def sync_color_control(sel: Entry | None = None) -> None:
        if sel is None and state["sel"]:
            sel = selected_entry()
        sid = sel["id"] if sel is not None else None
        ov = overrides.get(sid) if sid else None
        custom = ov.color if ov is not None else None
        if sel is not None:
            color = _text_colors(sel, ov)[0]
            hex_color = rgb_to_hex(color)
            fg = "#000000" if _relative_luminance(color) > 0.45 else "#ffffff"
            color_swatch.configure(bg=hex_color, activebackground=hex_color, fg=fg,
                                   state="normal")
            color_value.configure(text=hex_color if custom else "auto",
                                  fg="#ffd400" if custom else "#888888")
            color_auto.configure(state="normal" if custom else "disabled")
        else:
            color_swatch.configure(bg="#333333", activebackground="#333333", fg="#ffffff",
                                   state="disabled")
            color_value.configure(text="auto", fg="#888888")
            color_auto.configure(state="disabled")

    def pick_color(_e: Any = None) -> None:
        sel = selected_entry()
        if sel is None:
            return
        ov = overrides.get(sel["id"])
        current = _text_colors(sel, ov)[0]
        picked = colorchooser.askcolor(color=rgb_to_hex(current), parent=root, title="Text color")
        if not picked or picked[0] is None:
            return
        overrides.setdefault(sel["id"], Override()).color = rgb_to_hex(picked[0])
        sync_color_control(sel)
        render()

    def auto_color(_e: Any = None) -> None:
        if not state["sel"]:
            return
        ov = overrides.get(state["sel"])
        if ov is not None:
            ov.color = None
        sync_color_control()
        render()

    color_row = tk.Frame(font_box, bg="#222")
    color_row.pack(fill="x", pady=(6, 0))
    tk.Label(color_row, text="Text color:", bg="#222", fg="#ddd", font=("Segoe UI", 10)).pack(side="left")
    color_swatch = tk.Button(
        color_row, text="Pick...", width=7, command=pick_color, font=("Segoe UI", 8),
        state="disabled", bg="#333333", fg="#ffffff",
    )
    color_swatch.pack(side="left", padx=6)
    color_value = tk.Label(color_row, text="auto", bg="#222", fg="#888888", font=("Segoe UI", 8))
    color_value.pack(side="left")
    color_auto = tk.Button(
        color_row, text="Auto", command=auto_color, font=("Segoe UI", 8), state="disabled"
    )
    color_auto.pack(side="left", padx=(6, 0))

    tk.Button(font_row, text="Browse...", command=browse_font, font=("Segoe UI", 8)).pack(side="left", before=use_global_btn)

    info = tk.Label(right, bg="#222", fg="#fff", font=("Segoe UI", 11), anchor="nw", justify="left", wraplength=360)
    info.pack(side="top", fill="x", padx=8, pady=(8, 4))

    # ---- edit the translation of the selected text ----
    edit_box = tk.Frame(right, bg="#222")
    edit_box.pack(side="top", fill="x", padx=8)
    source_label = tk.Label(edit_box, bg="#222", fg="#9ad", font=("Segoe UI", 10), anchor="w",
                            justify="left", wraplength=360)
    source_label.pack(fill="x")
    tk.Label(edit_box, text="Translation (type to edit, Esc = done):", bg="#222", fg="#ddd",
             font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(4, 0))
    text_edit = tk.Text(edit_box, height=6, wrap="word", font=("Segoe UI", 11), undo=True,
                        bg="#111", fg="#fff", insertbackground="#fff", relief="flat")
    text_edit.pack(fill="x", pady=2)
    state["edit_id"] = ""  # sentinel: forces the first load_editor() call to run
    tk.Frame(right, bg="#222").pack(side="top", fill="both", expand=True)  # spacer
    footer = tk.Frame(right, bg="#222")
    footer.pack(side="bottom", fill="x", padx=8, pady=8)

    def page() -> PanelJob:
        return pages[state["page"]]

    def render(keep_scroll: bool = True) -> None:
        job = page()
        out, layouts = render_panel(
            job.image, job.entries, panel_font(style, job.name), overrides,
            float(style.get("line_spacing", DEFAULT_LINE_SPACING)),
        )
        state["layouts"] = layouts
        h, w = out.shape[:2]
        scale = min(1.0, max_display_width / w)
        state["scale"] = scale
        pil = Image.fromarray(out)
        if scale < 1.0:
            pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        y_view = canvas.yview()[0] if keep_scroll else 0.0
        canvas.delete("all")
        state["photo"] = ImageTk.PhotoImage(pil)
        canvas.create_image(0, 0, image=state["photo"], anchor="nw")
        for entry in job.entries:
            lay = layouts.get(entry["id"])
            if lay is None:
                continue
            bx, by, bw, bh = lay.box
            angle = float((overrides.get(entry["id"]) or Override()).rotation)
            sel = entry["id"] == state["sel"]
            if state["boxes"] or sel or lay.overflow:
                color = "#ffd400" if sel else ("#ff3b3b" if lay.overflow else "#3af")
                if abs(angle) < 0.01:
                    canvas.create_rectangle(
                        bx * scale - 3, by * scale - 3, (bx + bw) * scale + 3, (by + bh) * scale + 3,
                        outline=color, width=3 if sel else 1, dash=() if sel else (4, 3),
                    )
                else:
                    cx, cy = lay.center
                    pts: list[float] = []
                    for px, py in ((bx - 3, by - 3), (bx + bw + 3, by - 3),
                                   (bx + bw + 3, by + bh + 3), (bx - 3, by + bh + 3)):
                        rx, ry = _rotate_point(px, py, cx, cy, angle)
                        pts.extend((rx * scale, ry * scale))
                    canvas.create_polygon(
                        pts, fill="", outline=color, width=3 if sel else 1, dash=() if sel else (4, 3)
                    )
            if sel:
                cx, cy = lay.center
                for hx, hy in handle_points((bx - 3, by - 3, bw + 6, bh + 6)).values():
                    rx, ry = _rotate_point(hx, hy, cx, cy, angle)
                    rx, ry = rx * scale, ry * scale
                    canvas.create_oval(rx - HANDLE, ry - HANDLE, rx + HANDLE, ry + HANDLE,
                                       fill="#ffd400", outline="#000")
        place_centered(canvas, state, pil.width, pil.height)
        canvas.yview_moveto(y_view)
        root.title(f"Step 5 - typesetting - panel {state['page'] + 1}/{len(pages)}")
        refresh_font_box()
        update_info()

    def update_info() -> None:
        job = page()
        lines = [f"Panel {state['page'] + 1}/{len(pages)}: {job.name}", ""]  # font shown above
        overflow = [e["id"] for e in job.entries if state["layouts"].get(e["id"]) and state["layouts"][e["id"]].overflow]
        if overflow:
            lines.append("Does not fit (red): " + ", ".join(overflow))
            lines.append("")
        sel = next((e for e in job.entries if e["id"] == state["sel"]), None)
        if sel is not None:
            lay = state["layouts"].get(sel["id"])
            ov = overrides.get(sel["id"], Override())
            lines += [
                f"Selected: {sel['id']} [{sel['type']}]",
                f"Font size: {lay.size if lay else '-'}" + ("  (manual)" if ov.size else "  (auto)"),
                "Line height: "
                + (f"{ov.line_spacing:.2f}  (this text, [ / ] to change)" if ov.line_spacing is not None
                   else f"{float(style.get('line_spacing', DEFAULT_LINE_SPACING)):.2f}  (global, [ / ] for this text)"),
                f"Offset: dx={ov.dx}, dy={ov.dy}",
                (f"Text box: {ov.width} x {ov.height}  (manual, R = auto)" if ov.width and ov.height
                 else "Text box: auto (drag the yellow handles to resize)"),
                f"Rotation: {ov.rotation:g}°  (Q/W or the box above)",
                f"Text color: {ov.color or 'auto'}  (C or the swatch above)",
            ]
        else:
            lines.append("Click a text block to adjust or edit it.")
        info.configure(text="\n".join(lines))
        load_editor(sel)

    def load_editor(sel: Entry | None) -> None:
        """Show the selected text in the editor (only when the selection changes)."""
        sid = sel["id"] if sel is not None else None
        if state.get("edit_id") == sid:
            return
        state["edit_id"] = sid
        ov = overrides.get(sid) if sid else None
        sync_rotation_control(float(ov.rotation) if ov is not None else 0.0, enabled=sel is not None)
        sync_color_control(sel)
        text_edit.configure(state="normal")
        text_edit.delete("1.0", "end")
        if sel is None:
            source_label.configure(text="")
            text_edit.configure(state="disabled")
            return
        source_label.configure(text=f"Original: {sel.get('text', '')}")
        text_edit.insert("1.0", str(sel.get("translation", "")))
        text_edit.edit_reset()

    def on_text_edited(_e: Any = None) -> None:
        sid = state.get("edit_id")
        entry = next((e for e in page().entries if e["id"] == sid), None)
        if entry is None:
            return
        new_text = text_edit.get("1.0", "end-1c")
        if new_text == entry.get("translation", ""):
            return
        entry["translation"] = new_text
        # Re-render shortly after typing stops, not on every key.
        if state.get("render_job"):
            root.after_cancel(state["render_job"])
        state["render_job"] = root.after(250, lambda: (state.update(render_job=None), render()))

    def leave_editor(_e: Any = None) -> str:
        canvas.focus_set()
        return "break"  # Esc in the editor = done typing, not "cancel everything"

    text_edit.bind("<KeyRelease>", on_text_edited)
    text_edit.bind("<<Paste>>", lambda _e: root.after(1, on_text_edited))
    text_edit.bind("<<Cut>>", lambda _e: root.after(1, on_text_edited))
    text_edit.bind("<Escape>", leave_editor)

    def hit(event: Any) -> str | None:
        x = (canvas.canvasx(event.x) - state.get("ox", 0)) / state["scale"]
        y = canvas.canvasy(event.y) / state["scale"]
        best = None
        for entry in page().entries:
            lay = state["layouts"].get(entry["id"])
            if lay is None:
                continue
            angle = float((overrides.get(entry["id"]) or Override()).rotation)
            lx, ly = _rotate_point(x, y, lay.center[0], lay.center[1], -angle)
            bx, by, bw, bh = lay.box
            if bx - 10 <= lx <= bx + bw + 10 and by - 10 <= ly <= by + bh + 10:
                best = entry["id"]
        return best

    def to_image(event: Any) -> tuple[float, float]:
        return ((canvas.canvasx(event.x) - state.get("ox", 0)) / state["scale"],
                canvas.canvasy(event.y) / state["scale"])

    def handle_at(event: Any) -> str | None:
        """Which resize handle of the selected (possibly rotated) box is under the mouse."""
        lay = state["layouts"].get(state["sel"]) if state["sel"] else None
        if lay is None:
            return None
        x, y = to_image(event)
        ov = overrides.get(state["sel"])
        angle = float(ov.rotation) if ov is not None else 0.0
        cx, cy = lay.center
        bx, by, bw, bh = lay.box
        pad = 3 / state["scale"]
        reach = (HANDLE + 3) / state["scale"]
        for name, (hx, hy) in handle_points((bx - pad, by - pad, bw + 2 * pad, bh + 2 * pad)).items():
            hx, hy = _rotate_point(hx, hy, cx, cy, angle)
            if abs(x - hx) <= reach and abs(y - hy) <= reach:
                return name
        return None

    def on_press(event: Any) -> None:
        handle = handle_at(event)
        if handle:
            lay = state["layouts"][state["sel"]]
            ov = overrides.setdefault(state["sel"], Override())
            state["resize"] = (handle, to_image(event), lay.box, ov.dx, ov.dy, float(ov.rotation), lay.center)
            state["drag"] = None
            return
        state["resize"] = None
        state["sel"] = hit(event)
        state["drag"] = (event.x, event.y) if state["sel"] else None
        render()

    def on_resize(event: Any) -> None:
        handle, (mx0, my0), (bx, by, bw, bh), dx0, dy0, angle, (cx0, cy0) = state["resize"]
        mx, my = to_image(event)
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        def to_local(px: float, py: float) -> tuple[float, float]:
            dx, dy = px - cx0, py - cy0
            return dx * cos_a + dy * sin_a, -dx * sin_a + dy * cos_a

        lx0, ly0 = to_local(mx0, my0)
        lx, ly = to_local(mx, my)
        dmx, dmy = lx - lx0, ly - ly0
        x0, y0, x1, y1 = float(bx), float(by), float(bx + bw), float(by + bh)
        if "w" in handle:
            x0 = min(x1 - MIN_BOX, x0 + dmx)
        if "e" in handle:
            x1 = max(x0 + MIN_BOX, x1 + dmx)
        if "n" in handle:
            y0 = min(y1 - MIN_BOX, y0 + dmy)
        if "s" in handle:
            y1 = max(y0 + MIN_BOX, y1 + dmy)
        ov = overrides.setdefault(state["sel"], Override())
        ov.width, ov.height = int(round(x1 - x0)), int(round(y1 - y0))
        # The box is centred on (auto centre + offset). With a rotated box the centre
        # must move along the rotated local delta so the dragged edge follows the mouse.
        local_cx = (x0 + x1) / 2 - cx0
        local_cy = (y0 + y1) / 2 - cy0
        ov.dx = int(round(dx0 + local_cx * cos_a - local_cy * sin_a))
        ov.dy = int(round(dy0 + local_cx * sin_a + local_cy * cos_a))
        render()

    def on_hover(event: Any) -> None:
        cursor = HANDLE_CURSORS.get(handle_at(event) or "", "fleur")
        if str(canvas.cget("cursor")) != cursor:
            canvas.configure(cursor=cursor)

    def on_motion(event: Any) -> None:
        if state.get("resize"):
            on_resize(event)
            return
        if not state["drag"] or not state["sel"]:
            return
        px, py = state["drag"]
        dx = int(round((event.x - px) / state["scale"]))
        dy = int(round((event.y - py) / state["scale"]))
        if dx or dy:
            ov = overrides.setdefault(state["sel"], Override())
            ov.dx += dx
            ov.dy += dy
            state["drag"] = (event.x, event.y)
            render()

    def change_size(delta: int) -> None:
        sid = state["sel"]
        if not sid:
            return
        lay = state["layouts"].get(sid)
        ov = overrides.setdefault(sid, Override())
        base = ov.size or (lay.size if lay else 20)
        ov.size = max(8, min(120, base + delta))
        render()

    def change_line_spacing(delta: float) -> None:
        sid = state["sel"]
        if not sid:
            return
        ov = overrides.setdefault(sid, Override())
        base = ov.line_spacing if ov.line_spacing is not None else float(style.get("line_spacing", DEFAULT_LINE_SPACING))
        ov.line_spacing = round(max(0.6, min(3.0, base + delta)), 2)
        render()

    def reset(_e: Any = None) -> None:
        if state["sel"]:
            overrides.pop(state["sel"], None)
            sync_rotation_control(0.0, True)
            sync_color_control()
            render()

    def add_text(_e: Any = None) -> None:
        """Add a free text block at the centre of the visible area, with the current style."""
        text = simpledialog.askstring("Add text", "Text to add:", parent=root)
        if text is None or not text.strip():
            return
        job = page()
        used = {e["id"] for e in job.entries}
        n = 1
        while f"free_{Path(job.name).stem}_{n:02d}" in used:
            n += 1
        fid = f"free_{Path(job.name).stem}_{n:02d}"
        # Inherit the font size and line height that are in use right now.
        selected_layout = state["layouts"].get(state["sel"]) if state["sel"] else None
        selected_override = overrides.get(state["sel"]) if state["sel"] else None
        any_layout = next(iter(state["layouts"].values()), None)
        size = (selected_layout or any_layout).size if (selected_layout or any_layout) else 24
        own_line_spacing = (
            selected_override.line_spacing
            if selected_override is not None and selected_override.line_spacing is not None
            else None
        )
        own_rotation = float(selected_override.rotation) if selected_override is not None else 0.0
        own_color = selected_override.color if selected_override is not None else None
        line_spacing = (
            own_line_spacing if own_line_spacing is not None
            else float(style.get("line_spacing", DEFAULT_LINE_SPACING))
        )
        height, width = job.image.shape[:2]
        box_w = max(100, min(width - 20, int(width * 0.5)))
        box_h = max(60, int(round(size * line_spacing * 3)))
        box_w, box_h = min(box_w, width), min(box_h, height)
        view_x = (canvas.canvasx(max(1, canvas.winfo_width() // 2)) - state.get("ox", 0)) / state["scale"]
        view_y = canvas.canvasy(max(1, canvas.winfo_height() // 2)) / state["scale"]
        if not (0 <= view_x <= width and 0 <= view_y <= height):
            view_x, view_y = width / 2, height / 2
        x = int(round(min(max(0.0, view_x - box_w / 2), width - box_w)))
        y = int(round(min(max(0.0, view_y - box_h / 2), height - box_h)))
        job.entries.append(free_entry(job.name, n, text.strip(), [x, y, box_w, box_h], fid))
        overrides[fid] = Override(
            size=size, line_spacing=own_line_spacing, width=box_w, height=box_h,
            rotation=own_rotation, color=own_color,
        )
        state["sel"] = fid
        state["edit_id"] = None
        render(keep_scroll=True)

    def delete_text(_e: Any = None) -> None:
        """Remove the selected free text (detected dialogue regions are never deleted)."""
        sid = state["sel"]
        entry = next((e for e in page().entries if e["id"] == sid), None)
        if entry is None or entry.get("type") != "free":
            return
        page().entries.remove(entry)
        overrides.pop(sid, None)
        state["sel"] = None
        state["edit_id"] = None
        render(keep_scroll=True)

    def go(delta: int) -> None:
        new = state["page"] + delta
        if 0 <= new < len(pages):
            state["page"] = new
            state["sel"] = None
            render(keep_scroll=False)

    def toggle_boxes(_e: Any = None) -> None:
        state["boxes"] = not state["boxes"]
        render()

    def finish(_e: Any = None) -> None:
        on_text_edited()  # keep what was typed right before Ctrl+S
        state["ok"] = True
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", lambda _e: state.update(resize=None, drag=None))
    canvas.bind("<Motion>", on_hover)
    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    bind_recenter(canvas, state)
    canvas.bind("<Control-MouseWheel>", lambda e: change_size(1 if e.delta > 0 else -1))
    def shortcut(action: Callable[[], None]) -> Callable[[Any], None]:
        def _handler(_e: Any) -> None:
            if isinstance(root.focus_get(), (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text, tk.Spinbox)):
                return  # typing in the font box / translation editor
            action()

        return _handler

    for key in ("<plus>", "<equal>", "<KP_Add>"):
        root.bind(key, shortcut(lambda: change_size(1)))
    for key in ("<minus>", "<KP_Subtract>"):
        root.bind(key, shortcut(lambda: change_size(-1)))
    root.bind("<r>", shortcut(reset))
    root.bind("<R>", shortcut(reset))
    root.bind("<bracketleft>", shortcut(lambda: change_line_spacing(-0.05)))
    root.bind("<bracketright>", shortcut(lambda: change_line_spacing(0.05)))
    root.bind("<b>", shortcut(toggle_boxes))
    root.bind("<B>", shortcut(toggle_boxes))
    root.bind("<t>", shortcut(add_text))
    root.bind("<T>", shortcut(add_text))
    root.bind("<Delete>", shortcut(delete_text))
    root.bind("<q>", shortcut(lambda: rotate_by(-5)))
    root.bind("<Q>", shortcut(lambda: rotate_by(-5)))
    root.bind("<w>", shortcut(lambda: rotate_by(5)))
    root.bind("<W>", shortcut(lambda: rotate_by(5)))
    root.bind("<c>", shortcut(pick_color))
    root.bind("<C>", shortcut(pick_color))
    root.bind("<Left>", shortcut(lambda: go(-1)))
    root.bind("<Right>", shortcut(lambda: go(1)))
    canvas.bind("<ButtonPress-1>", lambda _e: canvas.focus_set(), add="+")
    root.bind("<Control-s>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())

    row1 = tk.Frame(footer, bg="#222")
    row1.pack(fill="x", pady=2)
    tk.Button(row1, text="A-", width=4, command=lambda: change_size(-1)).pack(side="left", padx=2)
    tk.Button(row1, text="A+", width=4, command=lambda: change_size(1)).pack(side="left", padx=2)
    tk.Button(row1, text="LH-  [", command=lambda: change_line_spacing(-0.05)).pack(side="left", padx=(8, 2))
    tk.Button(row1, text="LH+  ]", command=lambda: change_line_spacing(0.05)).pack(side="left", padx=2)
    tk.Button(row1, text="Reset (R)", command=reset).pack(side="left", padx=(8, 2))
    row2 = tk.Frame(footer, bg="#222")
    row2.pack(fill="x", pady=2)
    tk.Button(row2, text="+ Add text (T)", command=add_text).pack(side="left", padx=2)
    tk.Button(row2, text="Delete free text (Del)", command=delete_text).pack(side="left", padx=2)
    row3 = tk.Frame(footer, bg="#222")
    row3.pack(fill="x", pady=2)
    tk.Button(row3, text="< Prev (Left)", command=lambda: go(-1)).pack(side="left", padx=2)
    tk.Button(row3, text="Next (Right) >", command=lambda: go(1)).pack(side="left", padx=2)
    tk.Button(row3, text="Save (Ctrl+S)", command=finish).pack(side="right", padx=2)

    render(keep_scroll=False)
    root.after(50, root.focus_force)
    root.mainloop()
    return bool(state["ok"])


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def write_outputs(
    jobs: list[PanelJob],
    output_dir: Path,
    font_path: str,
    overrides: dict[str, Override],
    image_format: str = "png",
    stitch: bool = True,
    log_fn: Callable[[str], None] | None = print,
    line_spacing: float = DEFAULT_LINE_SPACING,
    panel_fonts: dict[str, str] | None = None,
) -> dict[str, Any]:
    ext = image_format.lower().lstrip(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[np.ndarray] = []
    report: dict[str, Any] = {"font": font_path, "line_spacing": line_spacing, "panels": []}
    current = set()
    for job in jobs:
        job_font = panel_font({"font": font_path, "panel_fonts": panel_fonts or {}}, job.name)
        out, layouts = render_panel(job.image, job.entries, job_font, overrides, line_spacing)
        stem = Path(job.name).stem
        current.add(stem)
        _save_rgb_array(out, output_dir / f"{stem}.{ext}", ext)
        rendered.append(out)
        report["panels"].append(
            {
                "filename": f"{stem}.{ext}",
                "font": job_font,
                "texts": [
                    {
                        "id": k, "size": v.size, "box": list(v.box), "lines": v.lines,
                        "overflow": v.overflow,
                        "rotation": float((overrides.get(k) or Override()).rotation),
                        "color": (overrides.get(k) or Override()).color,
                    }
                    for k, v in layouts.items()
                ],
            }
        )
    for old in output_dir.glob("panel_*.*"):
        if old.stem not in current:
            old.unlink()

    if stitch and rendered:
        width = max(img.shape[1] for img in rendered)
        parts = []
        for img in rendered:
            if img.shape[1] != width:
                scale = width / img.shape[1]
                img = cv2.resize(img, (width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_LANCZOS4)
            parts.append(img)
        strip = np.concatenate(parts, axis=0)
        # JPEG is limited to 65535 px; split very long chapters into several files.
        for old in output_dir.glob("chapter*.jpg"):
            old.unlink()
        limit = 60000
        chunks = [strip[i : i + limit] for i in range(0, strip.shape[0], limit)]
        for i, chunk in enumerate(chunks, start=1):
            name = "chapter.jpg" if len(chunks) == 1 else f"chapter_{i:02d}.jpg"
            _save_rgb_array(np.ascontiguousarray(chunk), output_dir / name, "jpg")
        report["chapter_files"] = ["chapter.jpg"] if len(chunks) == 1 else [f"chapter_{i:02d}.jpg" for i in range(1, len(chunks) + 1)]

    (output_dir / "layout.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    overflow = [t["id"] for p in report["panels"] for t in p["texts"] if t["overflow"]]
    if log_fn is not None and overflow:
        log_fn(f"  [!] Text does not fit in: {', '.join(overflow)} (adjust in the review window)")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step 5: typeset translations into the cleaned panels.")
    parser.add_argument("step4_dir", type=Path, help="Step 4 output directory (translations.json).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step5').")
    parser.add_argument("--cleaned", type=Path, default=None, help="Cleaned panels directory (default: sibling 'step3').")
    parser.add_argument(
        "--font", type=Path, default=None,
        help="Font file. Default: the font chosen last time (step5/style.json), else the first font in "
        "assets/fonts, else Segoe UI Semibold. It can also be changed in the --review window.",
    )
    parser.add_argument("--review", action="store_true", help="Open the window to adjust font size / position per text.")
    parser.add_argument("--no-stitch", action="store_true", help="Do not write the stitched chapter.jpg.")
    parser.add_argument("--format", dest="image_format", choices=["png", "jpg", "webp"], default="png")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    step4_dir: Path = args.step4_dir
    output_dir: Path = args.output or step4_dir.parent / "step5"
    cleaned_dir: Path = args.cleaned or step4_dir.parent / "step3"
    translations = step4_dir / "translations.json"
    if not translations.exists():
        print(f"{translations} not found - run Step 4 first.")
        return 1
    doc = json.loads(translations.read_text(encoding="utf-8"))
    style_path = output_dir / STYLE_FILE
    style = load_style(style_path)
    if args.font is not None or not style.get("font") or not Path(style["font"]).exists():
        style["font"] = str(find_font(args.font))

    source_dir = doc.get("source_dir")
    fill_missing_text_colors(doc, Path(source_dir) if source_dir else step4_dir.parent / "step2")
    free_path = output_dir / FREE_TEXTS_FILE
    jobs = load_jobs(doc, cleaned_dir, load_free_texts(free_path))
    total = sum(len(j.entries) for j in jobs)
    untranslated = sum(
        1 for p in doc.get("panels", []) for b in p.get("bubbles", [])
        if b.get("erased", True) and str(b.get("text", "")).strip() and not str(b.get("translation", "")).strip()
    )
    print(f"Typesetting {total} texts on {len(jobs)} panels...")
    if untranslated:
        print(f"  [!] {untranslated} erased regions have no translation (left empty).")

    overrides_path = output_dir / OVERRIDES_FILE
    overrides = load_overrides(overrides_path)
    if args.review:
        print("Adjust the text layout in the review window...")
        before = translation_snapshot(doc)
        if not review_layout_gui(jobs, style, overrides):
            print("Review cancelled - nothing was written.")
            return 1
        edited = [k for k, v in translation_snapshot(doc).items() if before.get(k) != v]
        if edited:
            save_translations(doc, step4_dir)
            print(f"Saved {len(edited)} edited translations to {translations} ({', '.join(edited)})")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.review:
        save_free_texts(free_path, jobs)
    save_overrides(overrides_path, overrides)
    save_style(style_path, style)
    font_path = style["font"]
    print(f"Font: {font_display_name(font_path)} ({font_path})")
    report = write_outputs(
        jobs, output_dir, font_path, overrides, args.image_format, stitch=not args.no_stitch,
        line_spacing=float(style.get("line_spacing", DEFAULT_LINE_SPACING)),
        panel_fonts=style.get("panel_fonts") or {},
    )
    chapter = ", ".join(report.get("chapter_files", []))
    print(f"Step 5 complete: {len(jobs)} panels -> {output_dir}" + (f" ({chapter})" if chapter else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
