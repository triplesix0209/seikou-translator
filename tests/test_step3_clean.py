"""Tests for Step 3: bubble detection, text cleaning and dialogue export (OCR is faked)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step3_clean import (
    TextLine,
    detect_bubbles,
    list_panels,
    load_selection,
    process_panels,
    save_selection,
)


def _line(text: str, x0: int, y0: int, x1: int, y1: int, score: float = 0.99) -> TextLine:
    return TextLine(text=text, score=score, polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _draw_glyphs(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Draw fake dark glyphs with gaps between them (like real characters)."""
    for x in range(x0 + 4, x1 - 14, 26):
        cv2.rectangle(img, (x, y0 + 8), (x + 12, y1 - 8), (10, 10, 10), -1)


def _make_panel() -> tuple[np.ndarray, list[TextLine]]:
    """Dark textured art with: one bubble holding 2 paragraphs, one box, one SFX, one noise."""
    rng = np.random.default_rng(0)
    img = rng.integers(20, 120, size=(600, 500, 3), dtype=np.uint8)
    # A soft bright glow in the artwork (gradient) - must NOT be treated as a bubble.
    yy, xx = np.mgrid[0:600, 0:500]
    glow = np.clip(255 - np.hypot(xx - 400, yy - 480) * 2.2, 0, 255).astype(np.uint8)
    img = np.maximum(img, glow[..., None])

    cv2.ellipse(img, (220, 160), (170, 120), 0, 0, 360, (0, 0, 0), 4)
    cv2.ellipse(img, (220, 160), (166, 116), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(img, (20, 420), (220, 500), (250, 250, 250), -1)

    lines = []
    # Paragraph 1 (two lines) and paragraph 2 (far below) inside the same bubble.
    for text, (x0, y0, x1, y1) in [("你好世界", (120, 80, 300, 110)), ("再见", (120, 112, 220, 142)),
                                   ("第二段", (150, 215, 290, 245))]:
        _draw_glyphs(img, x0, y0, x1, y1)
        lines.append(_line(text, x0, y0, x1, y1))
    _draw_glyphs(img, 40, 445, 200, 475)
    lines.append(_line("旁白", 40, 445, 200, 475))
    lines.append(_line("呼", 380, 300, 470, 400))  # big SFX on artwork
    lines.append(_line("mm", 360, 470, 380, 485, score=0.65))  # OCR noise on the glow
    return img, lines


def test_detect_bubbles_groups_splits_and_classifies() -> None:
    img, lines = _make_panel()
    bubbles = detect_bubbles(img, lines)
    by_text = {b.text: b for b in bubbles}

    assert set(by_text) == {"你好世界再见", "第二段", "旁白", "呼"}
    assert by_text["你好世界再见"].kind == "bubble"
    assert by_text["第二段"].kind == "bubble"
    assert by_text["旁白"].kind == "box"
    assert by_text["呼"].kind == "sfx" and by_text["呼"].mask is None
    # The two paragraphs share one bubble but get separate, non-overlapping regions.
    a, b = by_text["你好世界再见"].mask, by_text["第二段"].mask
    assert a is not None and b is not None and not np.any(a & b)


def test_process_panels_cleans_text_and_writes_dialogues(tmp_path: Path) -> None:
    img, lines = _make_panel()
    panels_dir = tmp_path / "step2"
    panels_dir.mkdir()
    Image.fromarray(img).save(panels_dir / "panel_001.png")
    Image.fromarray(img).save(panels_dir / "panel_002.png")
    (panels_dir / "panels.json").write_text(
        json.dumps({"panels": [{"filename": "panel_001.png"}, {"filename": "panel_002.png"}]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "step3"
    manifest = process_panels(
        panels_dir, out_dir, keep=["panel_002.png"], ocr_fn=lambda _img: lines, log_fn=None
    )

    assert [p["source"] for p in manifest["panels"]] == ["panel_002.png"]
    entries = manifest["panels"][0]["bubbles"]
    assert [e["id"] for e in entries] == ["p002_b01", "p002_b02", "p002_b03", "p002_b04"]
    assert all(e["translation"] == "" for e in entries)

    cleaned = np.asarray(Image.open(out_dir / "panel_002.png").convert("RGB"))
    # Text inside the bubble/box is gone, the bubble outline and the art glow are untouched.
    assert cleaned[90:105, 130:290].min() > 240
    assert cleaned[450:470, 50:190].min() > 240
    assert np.array_equal(cleaned[160, 50:54], img[160, 50:54])  # outline at x~50
    assert np.array_equal(cleaned[440:600, 300:500], img[440:600, 300:500])

    saved = json.loads((out_dir / "dialogues.json").read_text(encoding="utf-8"))
    assert saved == manifest
    script = (out_dir / "script.txt").read_text(encoding="utf-8")
    assert "[p002_b01] (bubble) 你好世界再见" in script
    assert (out_dir / "debug" / "panel_002.jpg").exists()


def test_selection_roundtrip(tmp_path: Path) -> None:
    panels = ["panel_001.png", "panel_002.png", "panel_003.png"]
    path = tmp_path / "selection.json"
    assert load_selection(path, panels) is None
    save_selection(path, panels, ["panel_003.png", "panel_001.png"])
    assert load_selection(path, panels) == ["panel_001.png", "panel_003.png"]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["drop"] == ["panel_002.png"]


def test_list_panels_uses_manifest_order(tmp_path: Path) -> None:
    for name in ["panel_002.png", "panel_010.png", "stitched.png"]:
        Image.new("RGB", (4, 4)).save(tmp_path / name)
    assert list_panels(tmp_path) == ["panel_002.png", "panel_010.png"]
    (tmp_path / "panels.json").write_text(
        json.dumps({"panels": [{"filename": "panel_010.png"}, {"filename": "panel_002.png"}]}),
        encoding="utf-8",
    )
    assert list_panels(tmp_path) == ["panel_010.png", "panel_002.png"]


def test_review_decisions_are_applied_and_remembered(tmp_path: Path) -> None:
    img, lines = _make_panel()
    panels_dir = tmp_path / "step2"
    panels_dir.mkdir()
    Image.fromarray(img).save(panels_dir / "panel_001.png")
    out_dir = tmp_path / "step3"

    def review(results) -> bool:
        for bubble in results[0].bubbles:
            if bubble.text == "旁白":
                bubble.erase = False  # user says: this one was detected by mistake
            if bubble.text == "呼":
                bubble.erase = True  # and this SFX should be erased after all
        return True

    manifest = process_panels(panels_dir, out_dir, ocr_fn=lambda _img: lines, review_fn=review, log_fn=None)
    assert manifest is not None
    erased = {e["text"]: e["erased"] for e in manifest["panels"][0]["bubbles"]}
    assert erased == {"你好世界再见": True, "第二段": True, "旁白": False, "呼": True}

    cleaned = np.asarray(Image.open(out_dir / "panel_001.png").convert("RGB"))
    assert np.array_equal(cleaned[440:480, 30:210], img[440:480, 30:210])  # box text kept
    assert not np.array_equal(cleaned[300:400, 380:470], img[300:400, 380:470])  # SFX inpainted
    assert "[kept]" in (out_dir / "script.txt").read_text(encoding="utf-8")

    # Next run without review reuses the saved decisions.
    again = process_panels(panels_dir, out_dir, ocr_fn=lambda _img: lines, log_fn=None)
    assert {e["text"]: e["erased"] for e in again["panels"][0]["bubbles"]} == erased

    # Cancelling the review writes nothing new.
    assert process_panels(panels_dir, tmp_path / "x", ocr_fn=lambda _img: lines,
                          review_fn=lambda _r: False, log_fn=None) is None
    assert not (tmp_path / "x" / "dialogues.json").exists()


def test_detect_bubbles_finds_dark_bubbles_but_not_text_on_art() -> None:
    """Black bubbles with a colored border (pink text) are bubbles; text on busy art is not."""
    rng = np.random.default_rng(3)
    img = rng.integers(60, 200, size=(600, 500, 3), dtype=np.uint8)
    # Two touching black bubbles with a pink border, like a double speech bubble.
    for cy in (150, 300):
        cv2.ellipse(img, (250, cy), (170, 85), 0, 0, 360, (230, 50, 110), 4)
    for cy in (150, 300):
        cv2.ellipse(img, (250, cy), (166, 81), 0, 0, 360, (0, 0, 0), -1)

    def pink_glyphs(x0: int, y0: int, x1: int, y1: int) -> None:
        for x in range(x0 + 4, x1 - 14, 26):
            cv2.rectangle(img, (x, y0 + 8), (x + 12, y1 - 8), (230, 50, 110), -1)

    lines = []
    # Bubble 1: two lines whose rects overlap a little (like real OCR output).
    for text, rect in [("小心点", (150, 110, 330, 145)), ("和我一样", (150, 140, 350, 175)),
                       ("似乎是", (160, 285, 330, 320))]:
        pink_glyphs(*rect)
        lines.append(_line(text, *rect))
    lines.append(_line("旁白文字", 40, 500, 260, 540))  # text right on the noisy artwork

    bubbles = detect_bubbles(img, lines)

    dark = sorted((b for b in bubbles if b.kind in ("bubble", "box")), key=lambda b: b.bbox[1])
    assert [b.text for b in dark] == ["小心点和我一样", "似乎是"]
    assert all(b.fill_color == (0, 0, 0) for b in dark)
    assert [b.kind for b in bubbles if b.text == "旁白文字"] == ["text"]


def test_split_panel_part_follows_its_parent_in_saved_selection(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    save_selection(path, ["panel_001.png", "panel_002.png", "panel_003.png"], ["panel_001.png", "panel_003.png"])
    panels = ["panel_001.png", "panel_001b.png", "panel_002.png", "panel_002b.png", "panel_003.png", "panel_004.png"]
    # 001b follows kept 001, 002b follows dropped 002, brand-new 004 is kept.
    assert load_selection(path, panels) == ["panel_001.png", "panel_001b.png", "panel_003.png", "panel_004.png"]


def test_clean_erases_lettering_but_keeps_drawings_inside_the_bubble() -> None:
    """A chibi face drawn inside a bubble must survive; only the text is repainted."""
    from seikou_translator.step3_clean import clean_panel

    rng = np.random.default_rng(5)
    img = rng.integers(20, 120, size=(500, 500, 3), dtype=np.uint8)
    cv2.ellipse(img, (250, 220), (200, 160), 0, 0, 360, (0, 0, 0), 4)
    cv2.ellipse(img, (250, 220), (196, 156), 0, 0, 360, (255, 255, 255), -1)
    _draw_glyphs(img, 140, 120, 360, 150)
    line = _line("难道是你搞的", 140, 120, 360, 150)
    # "Chibi face" well below the text, inside the bubble.
    cv2.circle(img, (250, 300), 40, (40, 30, 30), -1)
    cv2.circle(img, (235, 295), 6, (120, 80, 200), -1)

    bubbles = detect_bubbles(img, [line])
    assert [b.kind for b in bubbles] == ["bubble"]
    bubbles[0].erase = True
    out = clean_panel(img, bubbles)

    assert np.all(out[125:146, 145:356] == 255)  # lettering repainted with the bubble color
    assert np.array_equal(out[255:345, 205:295], img[255:345, 205:295])  # the face is untouched


def test_second_ocr_pass_finds_short_text_missed_on_the_full_panel() -> None:
    """'哦?' alone in a big bubble: the full-panel OCR misses it, the cropped bubble reads it."""
    from seikou_translator.step3_clean import rescue_missed_lines, _is_noise

    rng = np.random.default_rng(9)
    img = rng.integers(20, 120, size=(700, 600, 3), dtype=np.uint8)
    cv2.ellipse(img, (300, 250), (180, 150), 0, 0, 360, (0, 0, 0), 4)
    cv2.ellipse(img, (300, 250), (176, 146), 0, 0, 360, (255, 255, 255), -1)
    _draw_glyphs(img, 270, 230, 330, 270)
    calls = []

    def fake_ocr(image: np.ndarray) -> list[TextLine]:
        calls.append(image.shape)
        if image.shape[:2] == img.shape[:2]:
            return [_line("腾讯动漫", 480, 20, 590, 50)]  # the full panel: only the watermark
        # The bubble crop: text where it is in the crop (crop starts 10px before the bubble).
        scale = 2.0 if min(image.shape[:2]) < 300 else 1.0
        ox, oy = 300 - 176 - 10, 250 - 146 - 10  # white area starts inside the 4px outline
        x0, y0, x1, y1 = (int((v - o) * scale) for v, o in ((270, ox), (230, oy), (330, ox), (270, oy)))
        return [_line("哦？", x0, y0, x1, y1)]

    lines = fake_ocr(img)
    assert _is_noise(lines[0], 0.6)  # the watermark is never a text region
    extra = rescue_missed_lines(img, lines, fake_ocr)
    assert [(t.text, t.rect) for t in extra] == [("哦？", (270, 230, 330, 270))]
    bubbles = detect_bubbles(img, lines + extra)
    assert [(b.kind, b.text) for b in bubbles] == [("bubble", "哦？")]


def test_manual_brush_strokes_are_saved_and_erased(tmp_path: Path) -> None:
    """The user can paint extra areas to erase; strokes persist in manual_erase.json."""
    from seikou_translator.step3_clean import MANUAL_FILE, clean_panel, load_manual, manual_mask, save_manual

    rng = np.random.default_rng(11)
    img = rng.integers(20, 120, size=(300, 400, 3), dtype=np.uint8)
    strokes = [{"width": 16, "points": [[40, 60], [120, 60], [150, 90]]}]

    mask = manual_mask(strokes, img.shape[:2])
    assert mask[60, 60] and mask[90, 150] and not mask[200, 300]

    out = clean_panel(img, [], strokes)
    assert not np.array_equal(out[54:67, 35:125], img[54:67, 35:125])  # painted text is gone
    assert np.array_equal(out[200:260, 250:350], img[200:260, 250:350])  # the rest is untouched

    # Persist and reload the strokes.
    panels_dir = tmp_path / "step2"
    panels_dir.mkdir()
    Image.fromarray(img).save(panels_dir / "panel_001.png")
    out_dir = tmp_path / "step3"
    out_dir.mkdir()
    from seikou_translator.step3_clean import PanelResult

    save_manual(out_dir / MANUAL_FILE, [PanelResult("panel_001.png", img, [], strokes)])
    assert load_manual(out_dir / MANUAL_FILE) == {"panel_001.png": strokes}

    # A Step 3 run without review still applies the saved strokes.
    manifest = process_panels(panels_dir, out_dir, ocr_fn=lambda _img: [], log_fn=None)
    assert manifest is not None
    cleaned = np.asarray(Image.open(out_dir / "panel_001.png").convert("RGB"))
    assert not np.array_equal(cleaned[54:67, 35:125], img[54:67, 35:125])
    assert np.array_equal(cleaned[200:260, 250:350], img[200:260, 250:350])
    assert load_manual(out_dir / MANUAL_FILE) == {"panel_001.png": strokes}


def test_brush_strokes_from_review_are_saved_and_applied(tmp_path: Path) -> None:
    """Strokes painted in the review window are written to manual_erase.json and used."""
    from seikou_translator.step3_clean import MANUAL_FILE, load_manual

    img, lines = _make_panel()
    panels_dir = tmp_path / "step2"
    panels_dir.mkdir()
    Image.fromarray(img).save(panels_dir / "panel_001.png")
    out_dir = tmp_path / "step3"

    def review(results) -> bool:
        results[0].manual.append({"width": 24, "points": [[240, 300], [300, 340], [340, 380]]})
        return True

    manifest = process_panels(panels_dir, out_dir, ocr_fn=lambda _img: lines, review_fn=review, log_fn=None)
    assert manifest is not None
    strokes = load_manual(out_dir / MANUAL_FILE)["panel_001.png"]
    assert strokes[0]["width"] == 24 and len(strokes[0]["points"]) == 3
    cleaned = np.asarray(Image.open(out_dir / "panel_001.png").convert("RGB"))
    assert not np.array_equal(cleaned[295:385, 235:345], img[295:385, 235:345])


def test_box_erase_cleans_text_the_ocr_missed() -> None:
    """A narration box is repainted whole, so an undetected second line disappears too."""
    from seikou_translator.step3_clean import clean_panel

    rng = np.random.default_rng(13)
    img = rng.integers(20, 100, size=(400, 500, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 120), (420, 260), (255, 255, 255), -1)
    # Two lines of dark glyphs; OCR only found the first one.
    for y in (145, 205):
        for x in range(110, 390, 32):
            cv2.rectangle(img, (x, y), (x + 20, y + 28), (10, 10, 10), -1)
    line = _line("identified line", 110, 140, 390, 180)

    bubbles = detect_bubbles(img, [line])
    assert [(b.kind, b.erase) for b in bubbles] == [("box", False)]
    bubbles[0].erase = True
    out = clean_panel(img, bubbles)

    assert np.all(out[145:175, 110:390] == 255)  # detected line gone
    assert np.all(out[205:235, 110:390] == 255)  # missed line gone as well
    assert np.array_equal(out[118:121, 78:423], img[118:121, 78:423])  # box border untouched
