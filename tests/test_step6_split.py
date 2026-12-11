"""Tests for Step 6: choosing cut rows and writing the chapter parts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from seikou_translator.step6_split import (
    chapter_files,
    load_chapter,
    load_cuts,
    main,
    normalize_cuts,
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
    assert split_bounds(300, [100, 250]) == [(0, 100), (100, 250), (250, 300)]
    assert split_bounds(300, []) == [(0, 300)]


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
