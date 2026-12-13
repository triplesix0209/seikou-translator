"""Tests for Step 5: text layout inside bubbles and typeset output."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from seikou_translator.step5_typeset import (
    Override,
    find_font,
    layout_text,
    load_overrides,
    main,
    render_panel,
    save_overrides,
    wrap_text,
    _font,
)

FONT = str(find_font())


def _ellipse_polygon(cx: int, cy: int, ax: int, ay: int) -> list[list[int]]:
    pts = cv2.ellipse2Poly((cx, cy), (ax, ay), 0, 0, 360, 10)
    return pts.tolist()


def _bubble_panel() -> tuple[np.ndarray, dict]:
    img = np.full((500, 600, 3), 60, dtype=np.uint8)
    poly = _ellipse_polygon(300, 220, 200, 120)
    cv2.fillPoly(img, [np.asarray(poly, dtype=np.int32)], (255, 255, 255))
    cv2.polylines(img, [np.asarray(poly, dtype=np.int32)], True, (0, 0, 0), 4)
    entry = {
        "id": "p001_b01", "type": "bubble", "text": "你好", "erased": True,
        "translation": "Lần này thì đừng hòng thoát! Đầu hàng đi!",
        "polygon": poly, "bbox": [100, 100, 400, 240], "text_bbox": [200, 180, 200, 80],
        "fill_color": [255, 255, 255],
    }
    return img, entry


def test_wrap_text_respects_width_and_splits_long_words() -> None:
    font = _font(FONT, 20)
    lines = wrap_text("một hai ba bốn năm sáu bảy tám chín mười", font, 90)
    assert len(lines) > 1 and all(font.getlength(line) <= 90 for line in lines)
    long_word = wrap_text("Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", font, 60)
    assert len(long_word) > 1 and all(font.getlength(line) <= 60 for line in long_word)


def test_layout_fits_inside_bubble_and_is_centered() -> None:
    img, entry = _bubble_panel()
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(entry["polygon"], dtype=np.int32)], 1)
    lay = layout_text(entry["translation"], mask, FONT)
    assert not lay.overflow
    assert lay.size >= 20  # a roomy bubble should get a readable size
    x, y, w, h = lay.box
    assert mask[y, x] and mask[y + h - 1, x + w - 1] and mask[y, x + w - 1] and mask[y + h - 1, x]
    assert abs((x + w / 2) - 300) < 6 and abs((y + h / 2) - 220) < 6


def test_render_draws_only_inside_bubble_and_overrides_apply() -> None:
    img, entry = _bubble_panel()
    out, layouts = render_panel(img, [entry], FONT)
    changed = np.any(out != img, axis=2)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(entry["polygon"], dtype=np.int32)], 1)
    assert changed.sum() > 500
    assert not np.any(changed & (mask == 0))  # nothing drawn outside the bubble
    assert out[changed].mean() < 128  # dark text on the white bubble

    auto = layouts["p001_b01"]
    _, moved = render_panel(img, [entry], FONT, {"p001_b01": Override(size=auto.size - 4, dx=15, dy=-10)})
    lay = moved["p001_b01"]
    assert lay.size == auto.size - 4
    assert abs(lay.center[0] - (auto.center[0] + 15)) < 1e-6 and abs(lay.center[1] - (auto.center[1] - 10)) < 1e-6


def test_overrides_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "overrides.json"
    save_overrides(path, {"a": Override(size=18, dx=3), "b": Override(), "c": Override(dy=-2)})
    loaded = load_overrides(path)
    assert set(loaded) == {"a", "c"}
    assert loaded["a"].size == 18 and loaded["a"].dx == 3 and loaded["c"].size is None


def test_main_writes_panels_and_chapter(tmp_path: Path) -> None:
    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    Image.fromarray(img).save(chap / "step3" / "panel_002.png")
    kept = dict(entry, id="p002_b01", erased=False)  # text kept on the image: not typeset
    doc = {"panels": [
        {"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]},
        {"filename": "panel_002.png", "source": "panel_002.png", "bubbles": [kept]},
    ]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    assert main([str(chap / "step4"), "--font", FONT]) == 0
    out = chap / "step5"
    p1 = np.asarray(Image.open(out / "panel_001.png").convert("RGB"))
    p2 = np.asarray(Image.open(out / "panel_002.png").convert("RGB"))
    assert np.any(p1 != img) and np.array_equal(p2, img)
    chapter = Image.open(out / "chapter.jpg")
    assert chapter.size == (600, 1000)
    report = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert [t["id"] for t in report["panels"][0]["texts"]] == ["p001_b01"]
    assert report["panels"][1]["texts"] == []


def test_vietnamese_font_detection_and_listing() -> None:
    from seikou_translator.step5_typeset import list_vietnamese_fonts, supports_vietnamese

    assert supports_vietnamese(Path(FONT))
    symbol = Path("C:/Windows/Fonts/wingding.ttf")
    if symbol.exists():
        assert not supports_vietnamese(symbol)
    fonts = dict(list_vietnamese_fonts())
    import os

    assert os.path.normcase(FONT) in {os.path.normcase(p) for p in fonts.values()}
    assert all(supports_vietnamese(Path(p)) for p in list(fonts.values())[:5])


def test_chosen_font_is_remembered(tmp_path: Path) -> None:
    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]}]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    other = next((p for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahoma.ttf") if Path(p).exists()), FONT)
    assert main([str(chap / "step4"), "--font", other]) == 0
    style = json.loads((chap / "step5" / "style.json").read_text(encoding="utf-8"))
    assert Path(style["font"]) == Path(other)
    # Next run without --font keeps the chosen font.
    assert main([str(chap / "step4")]) == 0
    report = json.loads((chap / "step5" / "layout.json").read_text(encoding="utf-8"))
    assert Path(report["font"]) == Path(other)


def test_line_spacing_global_and_per_text() -> None:
    img, entry = _bubble_panel()
    entry = dict(entry, translation="một hai ba bốn năm sáu bảy tám chín mười mười một")
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(entry["polygon"], dtype=np.int32)], 1)
    forced = Override(size=20)
    tight = layout_text(entry["translation"], mask, FONT, forced, line_spacing=1.0)
    loose = layout_text(entry["translation"], mask, FONT, forced, line_spacing=1.6)
    assert len(tight.lines) == len(loose.lines) > 1
    assert abs(loose.line_height - 32.0) < 1e-6 and abs(tight.line_height - 20.0) < 1e-6
    own = layout_text(entry["translation"], mask, FONT, Override(size=20, line_spacing=2.0), line_spacing=1.0)
    assert abs(own.line_height - 40.0) < 1e-6  # per-text value wins over the global one


def test_per_panel_font_and_overrides_with_line_spacing(tmp_path: Path) -> None:
    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    for name in ("panel_001.png", "panel_002.png"):
        Image.fromarray(img).save(chap / "step3" / name)
    doc = {"panels": [
        {"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]},
        {"filename": "panel_002.png", "source": "panel_002.png", "bubbles": [dict(entry, id="p002_b01")]},
    ]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    other = next((p for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahoma.ttf") if Path(p).exists()), FONT)
    (chap / "step5").mkdir()
    (chap / "step5" / "style.json").write_text(
        json.dumps({"font": FONT, "line_spacing": 1.3, "panel_fonts": {"panel_002.png": other}}), encoding="utf-8"
    )
    (chap / "step5" / "overrides.json").write_text(
        json.dumps({"p001_b01": {"dx": 0, "dy": 0, "line_spacing": 1.5}}), encoding="utf-8"
    )

    assert main([str(chap / "step4")]) == 0
    report = json.loads((chap / "step5" / "layout.json").read_text(encoding="utf-8"))
    assert Path(report["panels"][0]["font"]) == Path(FONT)
    assert Path(report["panels"][1]["font"]) == Path(other)
    assert report["line_spacing"] == 1.3
    saved = load_overrides(chap / "step5" / "overrides.json")
    assert saved["p001_b01"].line_spacing == 1.5


def test_review_edits_are_saved_back_to_step4(tmp_path: Path, monkeypatch) -> None:
    """Translations edited in the Step 5 window go back into step4/translations.json + script.txt."""
    import seikou_translator.step5_typeset as step5

    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]}]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    def fake_review(jobs, style, overrides, **_kw):
        jobs[0].entries[0]["translation"] = "  Bản dịch đã sửa  \n"
        return True

    monkeypatch.setattr(step5, "review_layout_gui", fake_review)
    assert main([str(chap / "step4"), "--font", FONT, "--review"]) == 0

    saved = json.loads((chap / "step4" / "translations.json").read_text(encoding="utf-8"))
    assert saved["panels"][0]["bubbles"][0]["translation"] == "Bản dịch đã sửa"
    assert "Bản dịch đã sửa" in (chap / "step4" / "script.txt").read_text(encoding="utf-8")

    # Cancelling the window must not touch translations.json.
    def cancel_review(jobs, style, overrides, **_kw):
        jobs[0].entries[0]["translation"] = "should not be saved"
        return False

    monkeypatch.setattr(step5, "review_layout_gui", cancel_review)
    assert main([str(chap / "step4"), "--font", FONT, "--review"]) == 1
    saved = json.loads((chap / "step4" / "translations.json").read_text(encoding="utf-8"))
    assert saved["panels"][0]["bubbles"][0]["translation"] == "Bản dịch đã sửa"


def test_text_color_follows_original_lettering_when_readable(tmp_path: Path) -> None:
    from seikou_translator.step5_typeset import _text_colors, fill_missing_text_colors

    pink, black, white = [204, 41, 94], [0, 0, 0], [255, 255, 255]
    # Pink text on a black bubble: keep pink.
    assert _text_colors({"type": "bubble", "fill_color": black, "text_color": pink})[0] == (204, 41, 94)
    # Original color too close to the bubble color: fall back to black/white for readability.
    assert _text_colors({"type": "bubble", "fill_color": black, "text_color": [40, 10, 20]})[0] == (255, 255, 255)
    assert _text_colors({"type": "bubble", "fill_color": white, "text_color": [235, 235, 235]})[0] == (0, 0, 0)
    # No measured color (old data): black/white by bubble brightness.
    assert _text_colors({"type": "bubble", "fill_color": black})[0] == (255, 255, 255)

    # Old Step 3 output without text_color: measured from the original Step 2 panel.
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    for x in range(60, 220, 30):
        cv2.rectangle(img, (x, 80), (x + 14, 120), tuple(pink), -1)
    (tmp_path / "step2").mkdir()
    Image.fromarray(img).save(tmp_path / "step2" / "panel_001.png")
    entry = {"id": "p001_b01", "type": "bubble", "fill_color": black,
             "lines": [{"text": "x", "polygon": [[55, 75], [235, 75], [235, 125], [55, 125]]}]}
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]}]}
    fill_missing_text_colors(doc, tmp_path / "step2")
    assert entry["text_color"] == pink


def test_manual_text_box_size_controls_wrapping_and_font(tmp_path: Path) -> None:
    img, entry = _bubble_panel()
    from seikou_translator.step5_typeset import region_mask

    mask = region_mask(entry, img.shape[:2])
    text = entry["translation"]
    auto = layout_text(text, mask, FONT)
    narrow = layout_text(text, mask, FONT, Override(width=120, height=200))
    wide = layout_text(text, mask, FONT, Override(width=380, height=200))

    # The box is exactly what the user set, centred where the auto text was.
    assert narrow.box[2:] == (120, 200)
    assert abs(narrow.center[0] - auto.center[0]) < 1 and abs(narrow.center[1] - auto.center[1]) < 1
    # A narrower box wraps into more lines; every line fits the box width.
    assert len(narrow.lines) > len(wide.lines)
    font = _font(FONT, narrow.size)
    assert all(font.getlength(line) <= 120 for line in narrow.lines)
    assert narrow.size * 1.0 * len(narrow.lines) <= 200 and not narrow.overflow
    # Offsets move the manual box too; a forced size that cannot fit is flagged.
    moved = layout_text(text, mask, FONT, Override(width=120, height=200, dx=30, dy=-10))
    assert moved.box[0] == narrow.box[0] + 30 and moved.box[1] == narrow.box[1] - 10
    assert layout_text(text, mask, FONT, Override(width=60, height=40, size=40)).overflow

    path = tmp_path / "overrides.json"
    save_overrides(path, {"a": Override(width=150, height=90, dx=4)})
    loaded = load_overrides(path)["a"]
    assert (loaded.width, loaded.height, loaded.dx) == (150, 90, 4)


def test_free_text_roundtrip_and_rendering(tmp_path: Path) -> None:
    """Free text added in Step 5 keeps its content, font size and box across runs."""
    from seikou_translator.step5_typeset import (
        FREE_TEXTS_FILE,
        free_entry,
        load_free_texts,
        region_mask,
        save_free_texts,
    )

    # load/save round trip
    path = tmp_path / "free_texts.json"
    entries = [free_entry("panel_001.png", 1, "Ghi chú", [120, 90, 220, 80], "free_panel_001_01")]
    save_free_texts(path, [type("Job", (), {"name": "panel_001.png", "entries": entries})()])
    loaded = load_free_texts(path)
    assert loaded["panel_001.png"][0]["translation"] == "Ghi chú"
    assert loaded["panel_001.png"][0]["bbox"] == [120, 90, 220, 80]
    mask = region_mask(loaded["panel_001.png"][0], (500, 600))
    assert mask[100, 130] and mask[160, 330] and not mask[400, 500]

    img, bubble = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [bubble]}]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    (chap / "step5").mkdir()
    (chap / "step5" / FREE_TEXTS_FILE).write_text(
        json.dumps({"panel_001.png": [{"id": "free_panel_001_01", "text": "Ghi chú", "bbox": [40, 380, 220, 80]}]}),
        encoding="utf-8",
    )
    (chap / "step5" / "overrides.json").write_text(
        json.dumps({"free_panel_001_01": {"dx": 0, "dy": 0, "size": 18, "width": 220, "height": 80}}),
        encoding="utf-8",
    )
    before = (chap / "step4" / "translations.json").read_text(encoding="utf-8")

    assert main([str(chap / "step4"), "--font", FONT]) == 0
    out = np.asarray(Image.open(chap / "step5" / "panel_001.png").convert("RGB"))
    assert np.any(out[380:460, 40:260] != img[380:460, 40:260])  # the free text was drawn
    report = json.loads((chap / "step5" / "layout.json").read_text(encoding="utf-8"))
    assert "free_panel_001_01" in [t["id"] for t in report["panels"][0]["texts"]]
    assert (chap / "step4" / "translations.json").read_text(encoding="utf-8") == before

    # A second run without --review still renders the free text.
    assert main([str(chap / "step4")]) == 0
    again = np.asarray(Image.open(chap / "step5" / "panel_001.png").convert("RGB"))
    assert np.any(again[380:460, 40:260] != img[380:460, 40:260])


def test_review_can_add_and_save_free_text(tmp_path: Path, monkeypatch) -> None:
    import seikou_translator.step5_typeset as step5

    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]}]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    def fake_review(jobs, style, overrides, **_kw):
        free = step5.free_entry("panel_001.png", 1, "Chữ chèn thêm", [30, 380, 240, 90], "free_panel_001_01")
        jobs[0].entries.append(free)
        overrides[free["id"]] = step5.Override(size=22, line_spacing=1.3, width=240, height=90)
        return True

    monkeypatch.setattr(step5, "review_layout_gui", fake_review)
    assert main([str(chap / "step4"), "--font", FONT, "--review"]) == 0

    saved = step5.load_free_texts(chap / "step5" / step5.FREE_TEXTS_FILE)
    assert saved["panel_001.png"][0]["translation"] == "Chữ chèn thêm"
    assert saved["panel_001.png"][0]["bbox"] == [30, 380, 240, 90]
    out = np.asarray(Image.open(chap / "step5" / "panel_001.png").convert("RGB"))
    assert np.any(out[380:470, 30:270] != img[380:470, 30:270])


def test_rotation_roundtrip_and_render() -> None:
    """Text blocks can be rotated; the angle is saved in overrides.json."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "overrides.json"
        save_overrides(path, {"a": Override(rotation=35.5), "b": Override()})
        loaded = load_overrides(path)
        assert set(loaded) == {"a"} and abs(loaded["a"].rotation - 35.5) < 1e-6

    img = np.full((500, 500, 3), 120, dtype=np.uint8)
    entry = {
        "id": "free_1", "type": "free", "text": "", "translation": "WWWWWWWWWWWWWWWW",
        "erased": True, "bbox": [100, 220, 300, 60],
    }
    box = Override(size=20, width=300, height=60)
    out0, lay0 = render_panel(img, [entry], FONT, {"free_1": box})
    out90, lay90 = render_panel(img, [entry], FONT, {"free_1": Override(size=20, width=300, height=60, rotation=90)})
    assert lay0["free_1"].size == lay90["free_1"].size
    changed0 = np.any(out0 != img, axis=2)
    changed90 = np.any(out90 != img, axis=2)
    ys0, xs0 = np.nonzero(changed0)
    ys90, xs90 = np.nonzero(changed90)
    assert xs0.max() - xs0.min() > ys0.max() - ys0.min()  # horizontal text
    assert ys90.max() - ys90.min() > xs90.max() - xs90.min()  # rotated text becomes tall


def test_main_applies_saved_rotation(tmp_path: Path) -> None:
    img, entry = _bubble_panel()
    chap = tmp_path / "chap"
    (chap / "step3").mkdir(parents=True)
    (chap / "step4").mkdir()
    Image.fromarray(img).save(chap / "step3" / "panel_001.png")
    doc = {"panels": [{"filename": "panel_001.png", "source": "panel_001.png", "bubbles": [entry]}]}
    (chap / "step4" / "translations.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    (chap / "step5").mkdir()
    (chap / "step5" / "overrides.json").write_text(
        json.dumps({"p001_b01": {"dx": 0, "dy": 0, "size": 20, "width": 300, "height": 120, "rotation": 90}}),
        encoding="utf-8",
    )

    assert main([str(chap / "step4"), "--font", FONT]) == 0
    report = json.loads((chap / "step5" / "layout.json").read_text(encoding="utf-8"))
    assert report["panels"][0]["texts"][0]["rotation"] == 90.0
    out = np.asarray(Image.open(chap / "step5" / "panel_001.png").convert("RGB"))
    assert np.any(out != img)


def test_custom_text_color_roundtrip_and_render(tmp_path: Path) -> None:
    from seikou_translator.step5_typeset import _text_colors

    path = tmp_path / "overrides.json"
    save_overrides(path, {"a": Override(color="#123456")})
    loaded = load_overrides(path)["a"]
    assert loaded.color == "#123456"

    # Bubble: custom color, no outline.
    assert _text_colors({"type": "bubble", "fill_color": [255, 255, 255]}, Override(color="#ff0000"))[0] == (255, 0, 0)
    # Text on artwork: custom color with a contrasting outline.
    color, outline, width = _text_colors({"type": "free"}, Override(color="#ffff00"))
    assert color == (255, 255, 0) and outline == (0, 0, 0) and width == 3

    img, entry = _bubble_panel()
    out, _ = render_panel(img, [entry], FONT, {"p001_b01": Override(color="#ff0000")})
    red = (out[:, :, 0] > 200) & (out[:, :, 1] < 80) & (out[:, :, 2] < 80)
    assert red.sum() > 100  # the translation is drawn in red


def test_find_font_prefers_default_comic_font(tmp_path, monkeypatch) -> None:
    from seikou_translator import step5_typeset as s5

    installed = tmp_path / "Fonts"
    installed.mkdir()
    default = installed / s5.DEFAULT_FONT_FILES[0]
    default.write_bytes(b"")
    monkeypatch.setattr(s5, "font_dirs", lambda: [installed])
    assert s5.find_font(fonts_dir=tmp_path / "no_assets") == default
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "mine.ttf").write_bytes(b"")
    assert s5.find_font(fonts_dir=assets) == assets / "mine.ttf"  # assets/fonts still wins
