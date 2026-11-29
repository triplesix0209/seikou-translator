"""Tests for Step 2: vertical stitching and panel splitting."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step2_panels import (
    detect_contour_panels,
    detect_gutter_panels,
    list_image_files,
    main,
    process_chapter,
)


def _make_textured_block(
    height: int,
    width: int,
    base_color: tuple[int, int, int],
    seed: int,
) -> np.ndarray:
    """Create a non-uniform synthetic panel region."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width, 3), base_color, dtype=np.uint8)
    # Draw diagonal stripes and random speckles so rows are clearly non-uniform.
    for offset in range(0, width, 40):
        cv2.line(canvas, (offset, 0), (min(width - 1, offset + 60), height - 1), (20, 20, 20), 4)
    noise = rng.integers(-25, 26, size=(height, width, 3), dtype=np.int16)
    return np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_natural_sort(tmp_path: Path) -> None:
    for name in ["10.png", "2.png", "1.png", "notes.txt"]:
        path = tmp_path / name
        if name.endswith(".png"):
            Image.new("RGB", (50, 50), color=(255, 255, 255)).save(path)
        else:
            path.write_text("ignore", encoding="utf-8")

    files = list_image_files(tmp_path)
    assert [p.name for p in files] == ["1.png", "2.png", "10.png"]


def test_stitch_and_gutter_split_reunites_split_panel(tmp_path: Path) -> None:
    width = 300
    top_border = np.full((20, width, 3), 255, dtype=np.uint8)
    panel1 = _make_textured_block(140, width, (200, 120, 120), seed=1)
    gutter1 = np.full((30, width, 3), 255, dtype=np.uint8)
    panel2 = _make_textured_block(200, width, (120, 200, 120), seed=2)
    gutter2 = np.full((35, width, 3), 0, dtype=np.uint8)
    panel3 = _make_textured_block(160, width, (120, 120, 200), seed=3)
    bottom_border = np.full((25, width, 3), 255, dtype=np.uint8)

    full_strip = np.concatenate(
        [top_border, panel1, gutter1, panel2, gutter2, panel3, bottom_border],
        axis=0,
    )
    # Split across 3 raw slices so panel2 spans slice 1 and slice 2.
    # Slice 1 ends at y=290 (inside panel2, which covers y=[190, 390)).
    # Slice 2 ends at y=460 (inside panel3).
    slices = [
        full_strip[:290],
        full_strip[290:460],
        full_strip[460:],
    ]

    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for idx, sl in enumerate(slices, start=1):
        Image.fromarray(sl, mode="RGB").save(in_dir / f"slice_{idx}.png")

    manifest = process_chapter(
        input_dir=in_dir,
        output_dir=out_dir,
        mode="gutter",
        min_gutter_height=15,
        min_panel_height=80,
        save_stitched=True,
    )

    assert manifest["source_files"] == ["slice_1.png", "slice_2.png", "slice_3.png"]
    assert manifest["stitched_size"] == [width, full_strip.shape[0]]
    assert len(manifest["panels"]) == 3
    assert [p["bbox"][3] for p in manifest["panels"]] == [140, 200, 160]
    assert (out_dir / "stitched.png").exists()

    saved_manifest = json.loads((out_dir / "panels.json").read_text(encoding="utf-8"))
    assert saved_manifest == manifest
    for entry in manifest["panels"]:
        assert (out_dir / entry["filename"]).exists()


def test_gutter_split_handles_slight_noise() -> None:
    rng = np.random.default_rng(42)
    width = 300
    panel1 = _make_textured_block(120, width, (180, 160, 140), seed=10)
    gutter = np.clip(
        250 + rng.integers(-2, 3, size=(30, width, 3), dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)
    panel2 = _make_textured_block(130, width, (140, 160, 180), seed=11)

    strip = np.concatenate([panel1, gutter, panel2], axis=0)
    boxes = detect_gutter_panels(strip, row_std_threshold=8.0, min_gutter_height=15, min_panel_height=80)

    assert len(boxes) == 2
    assert boxes[0] == (0, 0, width, 120)
    assert boxes[1] == (0, 150, width, 130)


def test_contour_mode_2x2_page() -> None:
    canvas = np.full((600, 600, 3), 255, dtype=np.uint8)
    # 2x2 grid of bordered panels with distinct margins.
    rects = [
        (30, 30, 240, 240),    # top-left
        (320, 35, 250, 235),   # top-right
        (30, 320, 240, 240),   # bottom-left
        (320, 320, 250, 240),  # bottom-right
    ]
    for x, y, w, h in rects:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 0), 4)
        cv2.circle(canvas, (x + w // 2, y + h // 2), 30, (120, 120, 120), -1)

    ltr_boxes = detect_contour_panels(canvas, min_area_ratio=0.05, reading_order="ltr")
    assert len(ltr_boxes) == 4
    # Top row left-to-right, then bottom row left-to-right.
    assert ltr_boxes[0][0] < ltr_boxes[1][0]
    assert ltr_boxes[2][0] < ltr_boxes[3][0]
    assert ltr_boxes[0][1] < ltr_boxes[2][1]

    rtl_boxes = detect_contour_panels(canvas, min_area_ratio=0.05, reading_order="rtl")
    assert len(rtl_boxes) == 4
    # Top row right-to-left, then bottom row right-to-left.
    assert rtl_boxes[0][0] > rtl_boxes[1][0]
    assert rtl_boxes[2][0] > rtl_boxes[3][0]


def test_cli_end_to_end(tmp_path: Path) -> None:
    in_dir = tmp_path / "chapter_01"
    out_dir = tmp_path / "panels_out"
    in_dir.mkdir()

    width = 240
    p1 = _make_textured_block(120, width, (210, 180, 150), seed=21)
    gap = np.full((25, width, 3), 255, dtype=np.uint8)
    p2 = _make_textured_block(110, width, (150, 180, 210), seed=22)

    Image.fromarray(np.concatenate([p1, gap], axis=0)).save(in_dir / "1.jpg", quality=95)
    Image.fromarray(p2).save(in_dir / "2.jpg", quality=95)

    exit_code = main([str(in_dir), "-o", str(out_dir), "--mode", "gutter"])
    assert exit_code == 0

    manifest_path = out_dir / "panels.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["panels"]) == 2
    assert (out_dir / "panel_001.png").exists()
    assert (out_dir / "panel_002.png").exists()


def _crossed_black_band(height: int, width: int) -> np.ndarray:
    """Black gutter with bright vertical strokes (lightning) crossing it, ~10% of the width."""
    band = np.zeros((height, width, 3), dtype=np.uint8)
    for x in (40, 150, 260):
        band[:, x : x + 10] = (230, 120, 255)
    return band


def test_long_panel_is_split_on_gutter_crossed_by_art() -> None:
    width = 300
    white = np.full((30, width, 3), 255, dtype=np.uint8)
    normal = [_make_textured_block(200, width, (150, 150, 150), seed=s) for s in range(3)]
    # A normal-height panel with a dark crossed band inside must stay whole (dark scene).
    dark_scene = np.concatenate(
        [_make_textured_block(70, width, (120, 90, 160), 20), _crossed_black_band(60, width),
         _make_textured_block(70, width, (120, 90, 160), 21)], axis=0)
    # Two panels glued by a crossed black gutter: the strict test can't split them.
    glued = np.concatenate(
        [_make_textured_block(300, width, (120, 90, 160), 30), _crossed_black_band(60, width),
         _make_textured_block(300, width, (120, 90, 160), 31)], axis=0)
    parts = [normal[0], white, dark_scene, white, normal[1], white, glued, white, normal[2]]
    strip = np.concatenate(parts, axis=0)

    boxes = detect_gutter_panels(strip)

    heights = [h for _, _, _, h in boxes]
    assert heights == [200, 200, 200, 300, 300, 200]
    glued_top = 3 * 200 + 3 * 30
    assert boxes[3][1] == glued_top
    assert boxes[4][1] == glued_top + 360


def test_long_panel_split_never_cuts_through_a_speech_bubble() -> None:
    """A dark bubble with a bright outline sitting on the black gutter must stay whole."""
    width = 400
    white = np.full((30, width, 3), 255, dtype=np.uint8)
    normal = [_make_textured_block(200, width, (150, 150, 150), seed=s) for s in range(4)]
    top_art = _make_textured_block(300, width, (120, 90, 160), 40)
    gutter = np.zeros((160, width, 3), dtype=np.uint8)
    bottom_art = _make_textured_block(300, width, (120, 90, 160), 41)
    glued = np.concatenate([top_art, gutter, bottom_art], axis=0)
    # Bright strokes run through the gutter (like flames/lightning), so only the loose split can cut it.
    for x in (15, 370):
        glued[250:520, x : x + 12] = (90, 150, 255)
    # Bubble: black ellipse with a pink border straddling the top edge of the gutter
    # (the whole gutter band near it looks "black enough" to cut through).
    cv2.ellipse(glued, (200, 310), (90, 60), 0, 0, 360, (0, 0, 0), -1)
    cv2.ellipse(glued, (200, 310), (90, 60), 0, 0, 360, (230, 60, 120), 3)
    cv2.putText(glued, "AH", (175, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 60, 120), 2)
    parts = [normal[0], white, normal[1], white, glued, white, normal[2], white, normal[3]]
    strip = np.concatenate(parts, axis=0)
    glued_top = 2 * 200 + 2 * 30

    boxes = detect_gutter_panels(strip)

    inside = [b for b in boxes if glued_top <= b[1] < glued_top + 760]
    assert len(inside) == 2  # still split...
    bubble_top, bubble_bottom = glued_top + 310 - 63, glued_top + 310 + 63
    for _, y, _, h in inside:  # ...but no panel boundary crosses the bubble
        assert not (bubble_top < y < bubble_bottom)
        assert not (bubble_top < y + h < bubble_bottom)
