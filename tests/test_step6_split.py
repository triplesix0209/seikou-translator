"""Tests for Step 6: choosing cut rows and writing the chapter parts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from seikou_translator.step6_split import (
    chapter_files,
    choose_boundaries_for_max,
    fit_cuts_for_limit,
    load_chapter,
    load_cuts,
    main,
    merge_cuts,
    normalize_cuts,
    panel_boundaries,
    panel_files,
    split_bounds,
)


def _chapter(path: Path, height: int = 300, width: int = 20) -> np.ndarray:
    rows = np.arange(height, dtype=np.uint8).reshape(-1, 1, 1)
    img = np.repeat(np.repeat(rows, width, axis=1), 3, axis=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    return img


def test_normalize_cuts_filters_and_sorts() -> None:
    assert normalize_cuts([250, 100, 100, 5, 295, "150", None], 300) == [100, 150, 250]
    assert normalize_cuts([100, 110, 150], 300) == [100, 150]  # never make a tiny part
    assert split_bounds(300, [100, 250]) == [(0, 100), (100, 250), (250, 300)]
    assert split_bounds(300, []) == [(0, 300)]


def test_fit_cuts_for_limit_prefers_panel_edges() -> None:
    boundaries = [20000, 40000, 75000, 90000]
    assert fit_cuts_for_limit([16214], 112006, boundaries, limit=60000) == [16214, 75000]
    assert fit_cuts_for_limit([], 112006, [], limit=60000) == [60000]
    assert fit_cuts_for_limit([16214], 50000, boundaries, limit=60000) == [16214]


def test_panel_edges_are_always_cuts_and_extras_split_panels() -> None:
    assert merge_cuts([200], 300, [100, 250]) == [100, 200, 250]
    assert merge_cuts([245], 300, [100, 250]) == [100, 250]  # too close to the edge
    assert merge_cuts([], 300, [100, 250]) == [100, 250]
    assert merge_cuts([50], 300, []) == [50]


def test_chapter_files_and_load_uses_layout_order(tmp_path: Path) -> None:
    Image.new("RGB", (10, 20)).save(tmp_path / "chapter_01.jpg")
    Image.new("RGB", (10, 30)).save(tmp_path / "chapter_02.jpg")
    (tmp_path / "layout.json").write_text(
        json.dumps({"chapter_files": ["chapter_02.jpg", "chapter_01.jpg"]}), encoding="utf-8"
    )
    files = chapter_files(tmp_path)
    assert [p.name for p in files] == ["chapter_02.jpg", "chapter_01.jpg"]
    assert load_chapter(files).shape == (50, 10, 3)


def test_main_writes_numbered_parts_and_remembers_cuts(tmp_path: Path) -> None:
    step5 = tmp_path / "step5"
    img = _chapter(step5 / "chapter.png", 300)
    (step5 / "layout.json").write_text(json.dumps({"chapter_files": ["chapter.png"]}), encoding="utf-8")
    out = tmp_path / "step6"

    assert main([str(step5), "-o", str(out), "--cuts", "100,250", "--format", "png"]) == 0
    parts = sorted(out.glob("chapter_*.png"))
    assert [p.name for p in parts] == ["chapter_01.png", "chapter_02.png", "chapter_03.png"]
    assert [Image.open(p).size for p in parts] == [(20, 100), (20, 150), (20, 50)]
    assert np.array_equal(np.asarray(Image.open(parts[0]).convert("RGB")), img[:100])
    cuts = json.loads((out / "cuts.json").read_text(encoding="utf-8"))
    assert cuts["cuts"] == [100, 250] and cuts["parts"] == 3
    assert load_cuts(out / "cuts.json", 300) == [100, 250]

    # Running again without --cuts reuses the saved rows.
    assert main([str(step5), "-o", str(out), "--format", "png"]) == 0
    assert len(list(out.glob("chapter_*.png"))) == 3

    # No cuts = one whole chapter image (and old numbered parts are removed).
    assert main([str(step5), "-o", str(out), "--cuts", "", "--format", "png"]) == 0
    assert (out / "chapter.png").exists()
    assert not list(out.glob("chapter_*.png"))
    assert Image.open(out / "chapter.png").size == (20, 300)


def _panel_chapter(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """A Step 5 output with 3 panels (100 + 150 + 50 px) and the stitched chapter."""
    step5 = tmp_path / "step5"
    step5.mkdir()
    img = _chapter(step5 / "chapter.png", 300)
    panels = [("panel_001.png", 0, 100), ("panel_002.png", 100, 250), ("panel_003.png", 250, 300)]
    for name, y0, y1 in panels:
        Image.fromarray(img[y0:y1]).save(step5 / name)
    (step5 / "layout.json").write_text(
        json.dumps(
            {
                "panels": [{"filename": name} for name, _, _ in panels],
                "chapter_files": ["chapter.png"],
            }
        ),
        encoding="utf-8",
    )
    return step5, img


def test_panel_boundaries_and_snapping(tmp_path: Path) -> None:
    step5, _img = _panel_chapter(tmp_path)
    assert [p.name for p in panel_files(step5)] == ["panel_001.png", "panel_002.png", "panel_003.png"]
    assert panel_boundaries(step5, 300) == [100, 250]
    # Free rows snap to the nearest panel edge.
    assert normalize_cuts([90, 240], 300, boundaries=[100, 250]) == [100, 250]
    # Auto split prefers panel edges but can split a long panel.
    assert choose_boundaries_for_max([100, 250], 300, 250) == [250]
    assert choose_boundaries_for_max([100, 250], 300, 160) == [100, 250]
    # With no usable panel edge inside the limit, the panel itself is split.
    assert choose_boundaries_for_max([], 300, 100) == [100, 200]
    assert choose_boundaries_for_max([], 250, 100) == [100, 200]


def test_main_uses_free_cuts_and_panel_boundaries(tmp_path: Path) -> None:
    step5, _img = _panel_chapter(tmp_path)
    out = tmp_path / "step6"

    # Panel edges are always pages; a manual row inside a panel adds an extra page.
    assert main([str(step5), "-o", str(out), "--cuts", "200", "--format", "png"]) == 0
    parts = sorted(out.glob("chapter_*.png"))
    assert [Image.open(p).size for p in parts] == [(20, 100), (20, 100), (20, 50), (20, 50)]
    cuts = json.loads((out / "cuts.json").read_text(encoding="utf-8"))
    assert cuts["cuts"] == [100, 200, 250]
    assert cuts["extra_cuts"] == [200]
    assert cuts["panel_boundaries"] == [100, 250]

    # --split-every also splits a long panel when no panel edge fits the limit.
    assert main([str(step5), "-o", str(out), "--split-every", "120", "--format", "png"]) == 0
    parts = sorted(out.glob("chapter_*.png"))
    assert [Image.open(p).size for p in parts] == [(20, 100), (20, 120), (20, 30), (20, 50)]

    # No chapter image (e.g. Step 5 --no-stitch): rebuild the strip from the panels.
    (step5 / "chapter.png").unlink()
    assert main([str(step5), "-o", str(out), "--split-every", "250", "--format", "png"]) == 0
    parts = sorted(out.glob("chapter_*.png"))
    assert [Image.open(p).size for p in parts] == [(20, 100), (20, 150), (20, 50)]
