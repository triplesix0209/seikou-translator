"""Tests for Step 1: auto-scroll screenshot capture and overlap trimming."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from seikou_translator.step1_capture import (
    Region,
    capture_scrolling_region,
    crop_static_vertical_margins,
    find_vertical_overlap,
    trim_overlapping_frames,
    window_candidates_at,
)
from seikou_translator.step2_panels import process_chapter


def _make_rich_strip(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Create a vertically distinct textured RGB strip for overlap matching tests."""
    rng = np.random.default_rng(seed)
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    # Unique gradient + textured shapes per vertical slice so every y-band is distinct.
    for y in range(height):
        strip[y, :, 0] = int((y * 255) / max(1, height - 1))
        strip[y, :, 1] = int(((height - 1 - y) * 200) / max(1, height - 1))
        strip[y, :, 2] = (y * 3) % 256

    # Draw continuous diagonal stripes so there are no false horizontal gutters inside a panel.
    for x in range(0, width, 45):
        cv2.line(strip, (x, 0), (min(width - 1, x + 70), height - 1), (40, 180, 220), 4)

    for y in range(20, height - 20, 45):
        x = (y * 7) % max(40, width - 60)
        color = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.rectangle(strip, (x, y - 10), (x + 50, y + 15), color, -1)
        cv2.putText(
            strip,
            f"Y{y}",
            (10, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
    return strip


def test_find_vertical_overlap_exact_and_noisy() -> None:
    strip = _make_rich_strip(700, 320, seed=1)
    prev_img = strip[0:300]
    curr_img = strip[180:480]  # 120px overlap (y=180..300)

    assert find_vertical_overlap(prev_img, curr_img) == 120

    rng = np.random.default_rng(99)
    noisy_curr = np.clip(
        curr_img.astype(np.int16) + rng.integers(-2, 3, size=curr_img.shape, dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)
    assert find_vertical_overlap(prev_img, noisy_curr) == 120

    disjoint_img = strip[400:700]
    assert find_vertical_overlap(prev_img, disjoint_img) == 0


def test_find_vertical_overlap_with_leading_white_gutter() -> None:
    width = 320
    top_art = _make_rich_strip(220, width, seed=2)
    gutter = np.full((80, width, 3), 255, dtype=np.uint8)
    bottom_art = _make_rich_strip(260, width, seed=3)
    strip = np.concatenate([top_art, gutter, bottom_art], axis=0)

    # Frame 1 ends inside bottom_art (y=0..340)
    # Frame 2 starts right at the white gutter (y=220..520), so overlap is 120px
    # and the top 80px of Frame 2 is completely solid white.
    prev_img = strip[0:340]
    curr_img = strip[220:520]

    overlap = find_vertical_overlap(prev_img, curr_img)
    assert overlap == 120


def test_trim_overlapping_frames_reconstructs_strip() -> None:
    strip = _make_rich_strip(660, 300, seed=4)
    win_h = 300
    stride = 180  # 120px (40%) overlap between consecutive windows
    frames = [
        strip[0:300],
        strip[180:480],
        strip[360:660],
        strip[360:660],  # duplicate tail frame should be dropped
    ]

    trimmed, overlaps = trim_overlapping_frames(frames)
    assert overlaps == [120, 120, 300]
    assert len(trimmed) == 3

    reconstructed = np.concatenate(trimmed, axis=0)
    assert np.array_equal(reconstructed, strip)


def test_capture_scrolling_region_stops_at_end_and_feeds_step2(tmp_path: Path) -> None:
    width = 300
    p1 = _make_rich_strip(160, width, seed=10)
    g1 = np.full((30, width, 3), 255, dtype=np.uint8)
    p2 = _make_rich_strip(180, width, seed=11)
    g2 = np.full((30, width, 3), 0, dtype=np.uint8)
    p3 = _make_rich_strip(160, width, seed=12)
    full_strip = np.concatenate([p1, g1, p2, g2, p3], axis=0)  # height = 560

    win_h = 260
    positions = [0, 150, 300, 300, 300, 300]
    idx = {"val": 0}

    def fake_grab(_region: Region) -> np.ndarray:
        y = positions[min(idx["val"], len(positions) - 1)]
        return full_strip[y : y + win_h].copy()

    def fake_scroll() -> None:
        idx["val"] += 1

    capture_dir = tmp_path / "captured"
    panels_dir = tmp_path / "panels"

    manifest = capture_scrolling_region(
        region=(100, 100, width, win_h),
        output_dir=capture_dir,
        interval=0.0,
        delay=0.0,
        max_frames=20,
        stop_repeats=2,
        keep_raw=True,
        grab_fn=fake_grab,
        scroll_fn=fake_scroll,
        sleep_fn=lambda _t: None,
    )

    assert manifest["captured_frames"] == 3
    assert manifest["saved_slices"] == 3
    assert manifest["overlaps"] == [110, 110]
    assert (capture_dir / "capture.json").exists()
    assert len(list((capture_dir / "raw_frames").glob("frame_*.png"))) == 3

    saved_manifest = json.loads((capture_dir / "capture.json").read_text(encoding="utf-8"))
    assert saved_manifest == manifest

    step2_manifest = process_chapter(
        input_dir=capture_dir,
        output_dir=panels_dir,
        mode="gutter",
        min_gutter_height=15,
        min_panel_height=80,
    )
    assert len(step2_manifest["panels"]) == 3
    assert [p["bbox"][3] for p in step2_manifest["panels"]] == [160, 180, 160]


def test_detect_and_crop_static_header_then_trim() -> None:
    width = 300
    strip = _make_rich_strip(600, width, seed=31)
    header = np.full((40, width, 3), 245, dtype=np.uint8)
    cv2.putText(header, "APP BAR", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    raw_frames = [
        np.concatenate([header, strip[0:260]], axis=0),
        np.concatenate([header, strip[120:380]], axis=0),
        np.concatenate([header, strip[240:500]], axis=0),
        np.concatenate([header, strip[340:600]], axis=0),
    ]

    cropped, (top_crop, bot_crop) = crop_static_vertical_margins(raw_frames)
    assert (top_crop, bot_crop) == (40, 0)

    trimmed, overlaps = trim_overlapping_frames(cropped)
    assert overlaps == [140, 140, 160]
    reconstructed = np.concatenate(trimmed, axis=0)
    assert np.array_equal(reconstructed, strip)


def test_high_overlap_92_percent() -> None:
    strip = _make_rich_strip(600, 300, seed=42)
    prev_img = strip[0:500]
    curr_img = strip[40:540]  # 460px overlap = 92% of 500px window

    overlap = find_vertical_overlap(prev_img, curr_img)
    assert overlap == 460



def test_capture_streams_slices_and_adapts_scroll(tmp_path: Path) -> None:
    """Adaptive wheel scrolling should grow the step and still reconstruct the page exactly."""
    width, win_h = 240, 200
    strip = _make_rich_strip(3000, width, seed=77)
    state = {"y": 0, "amounts": []}

    def fake_grab(_region: Region) -> np.ndarray:
        return strip[state["y"] : state["y"] + win_h].copy()

    def fake_scroll(amount: int) -> None:
        state["amounts"].append(amount)
        # 1 wheel unit == 0.25px; page stops at the bottom.
        state["y"] = min(len(strip) - win_h, state["y"] + amount // 4)

    out_dir = tmp_path / "cap"
    manifest = capture_scrolling_region(
        region=(0, 0, width, win_h),
        output_dir=out_dir,
        interval=0.0,
        delay=0.0,
        grab_fn=fake_grab,
        scroll_fn=fake_scroll,
        sleep_fn=lambda _t: None,
        adaptive=True,
        log_fn=None,
    )

    assert state["amounts"][-1] > state["amounts"][0] * 2
    slices = [np.asarray(cv2.cvtColor(cv2.imread(str(out_dir / f)), cv2.COLOR_BGR2RGB)) for f in manifest["files"]]
    assert np.array_equal(np.concatenate(slices, axis=0), strip)


def test_capture_stops_and_cuts_at_end_marker(tmp_path: Path) -> None:
    width, win_h = 240, 200
    content = _make_rich_strip(900, width, seed=5)
    marker = np.full((60, width, 3), 243, dtype=np.uint8)
    cv2.putText(marker, "END BAR", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    comments = _make_rich_strip(1500, width, seed=6)
    page = np.concatenate([content, marker, comments], axis=0)
    state = {"y": 0}

    def fake_grab(_region: Region) -> np.ndarray:
        return page[state["y"] : state["y"] + win_h].copy()

    def fake_scroll() -> None:
        state["y"] = min(len(page) - win_h, state["y"] + 120)

    out_dir = tmp_path / "cap"
    manifest = capture_scrolling_region(
        region=(0, 0, width, win_h),
        output_dir=out_dir,
        interval=0.0,
        delay=0.0,
        grab_fn=fake_grab,
        scroll_fn=fake_scroll,
        sleep_fn=lambda _t: None,
        log_fn=None,
        end_marker=marker,
    )
    slices = [cv2.cvtColor(cv2.imread(str(out_dir / f)), cv2.COLOR_BGR2RGB) for f in manifest["files"]]
    assert np.array_equal(np.concatenate(slices, axis=0), content)


def test_small_overlap_when_busiest_bands_are_below_it() -> None:
    """A far scroll leaves a small overlap; the most textured bands lie below it and must not hide it."""
    strip = _make_rich_strip(1820, 300, seed=7)
    rng = np.random.default_rng(7)
    # Heavy noise from y=1000 on: in curr_img that starts at y=180, right after the overlap.
    strip[1000:] = rng.integers(0, 256, size=strip[1000:].shape, dtype=np.uint8)
    prev_img = strip[0:1000]
    curr_img = strip[820:1820]  # 180px overlap

    assert find_vertical_overlap(prev_img, curr_img) == 180


def test_window_candidates_pick_front_window_innermost_first() -> None:
    browser = ((0, 0, 1000, 800), [(0, 80, 1000, 720), (0, 0, 1000, 80), (0, 0, 1000, 800)])
    behind = ((0, 0, 1920, 1080), [])
    windows = [browser, behind]  # front to back

    # Inside the page area: page widget first, then the whole browser window.
    assert window_candidates_at(windows, 500, 400) == [(0, 80, 1000, 720), (0, 0, 1000, 800)]
    # Outside the browser: falls through to the window behind it.
    assert window_candidates_at(windows, 1500, 400) == [(0, 0, 1920, 1080)]
    assert window_candidates_at(windows, 3000, 3000) == []


def test_capture_escalates_scroll_when_small_scrolls_are_ignored(tmp_path: Path) -> None:
    """Apps that ignore tiny wheel scrolls must not stall the capture at 1 notch."""
    width, win_h = 240, 200
    strip = _make_rich_strip(1500, width, seed=88)
    state = {"y": 0}

    def fake_grab(_region: Region) -> np.ndarray:
        return strip[state["y"] : state["y"] + win_h].copy()

    def fake_scroll(amount: int) -> None:
        if amount < 3 * 120:  # fewer than 3 notches: ignored, like an Android emulator
            return
        state["y"] = min(len(strip) - win_h, state["y"] + amount // 4)

    out_dir = tmp_path / "cap"
    manifest = capture_scrolling_region(
        region=(0, 0, width, win_h),
        output_dir=out_dir,
        interval=0.0,
        delay=0.0,
        grab_fn=fake_grab,
        scroll_fn=fake_scroll,
        sleep_fn=lambda _t: None,
        adaptive=True,
        log_fn=None,
    )

    slices = [np.asarray(cv2.cvtColor(cv2.imread(str(out_dir / f)), cv2.COLOR_BGR2RGB)) for f in manifest["files"]]
    assert np.array_equal(np.concatenate(slices, axis=0), strip)


def test_esc_stops_capture_immediately_and_keeps_slices(tmp_path: Path) -> None:
    """Esc pressed during a wait must stop at once (no more scrolling) and keep what was captured."""
    width, win_h = 240, 200
    strip = _make_rich_strip(3000, width, seed=99)
    state = {"y": 0, "scrolls": 0, "sleeps": 0, "sleeps_at_esc": -1}

    def fake_grab(_region: Region) -> np.ndarray:
        return strip[state["y"] : state["y"] + win_h].copy()

    def fake_scroll() -> None:
        state["scrolls"] += 1
        state["y"] = min(len(strip) - win_h, state["y"] + 120)
        if state["scrolls"] == 2:
            state["sleeps_at_esc"] = state["sleeps"]

    def fake_sleep(_t: float) -> None:
        state["sleeps"] += 1

    out_dir = tmp_path / "cap"
    manifest = capture_scrolling_region(
        region=(0, 0, width, win_h),
        output_dir=out_dir,
        interval=0.5,
        delay=0.0,
        grab_fn=fake_grab,
        scroll_fn=fake_scroll,
        sleep_fn=fake_sleep,
        stop_check=lambda: state["scrolls"] >= 2,  # "Esc" pressed right after the 2nd scroll
        log_fn=None,
    )

    assert state["scrolls"] == 2
    assert state["sleeps"] == state["sleeps_at_esc"]  # no waiting at all after Esc
    assert manifest["saved_slices"] >= 1
    assert all((out_dir / f).exists() for f in manifest["files"])
