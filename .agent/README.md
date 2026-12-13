# Agent Handoff Guide — Seikou Translator

This document is the context and engineering handoff for any AI agent continuing work on `seikou-translator`.

---

## 1. Project Goal & Pipeline Roadmap

Automated Chinese manhua / webtoon translation pipeline on **Windows**, designed for vertical-scroll comics (e.g. Tencent Comic desktop viewer).

**Step numbering is strictly 1-based (`Step 1`, `Step 2`, ...):**

| Step | Status | Purpose | Entrypoint / Module |
| --- | --- | --- | --- |
| **Step 1** | **Done** | Auto-scroll screen capture, static header/footer removal, vertical overlap trimming | `step1.py` / `src/seikou_translator/step1_capture.py` |
| **Step 2** | **Done** | Vertical image stitching & panel splitting (`gutter` or `contour` mode) | `step2.py` / `src/seikou_translator/step2_panels.py` |
| **Step 3** | **Done** | Panel picker (tkinter), RapidOCR Chinese OCR, bubble/box detection (flat bright region around text), bubble interior repaint, **freehand brush to paint extra areas to erase** (`manual_erase.json`), dialogue export (`dialogues.json` + `script.txt` + `debug/`) | `step3.py` / `src/seikou_translator/step3_clean.py` |
| **Step 4** | **Done** | Rough translation (local Ollama `/api/chat` via `urllib`, chunked JSON prompt with structured output + glossary; Google Translate free fallback/alternative) + tkinter review/edit window | `step4.py` / `src/seikou_translator/step4_translate.py` |
| **Step 5** | **Done** | Typesetting: Pillow text layout inside each bubble polygon (eroded mask, centred on the deepest point, largest size whose wrapped lines fit), tkinter adjust window (size/offset/box/line-height/rotation/**text color** overrides), **free text insertion with the current font/size/line-height/rotation/color** (`free_texts.json`), stitched `chapter.jpg` | `step5.py` / `src/seikou_translator/step5_typeset.py` |
| **Step 6** | **Done** | Split the long stitched chapter **into pages**: every Step 5 panel edge is an automatic page break, and the tkinter window pages through the panels with Left/Right so the user can **left-click an extra cut inside a panel** (right-click removes it) to split a long panel further; a **yellow dashed guide follows the mouse**, the red cut line is labelled with the Y row and the window **auto-scrolls to it**, Clear extra cuts / Undo; writes `chapter_NN.jpg` parts + `cuts.json`; `--split-every N` splits long panels so each page is under N px | `step6.py` / `src/seikou_translator/step6_split.py` |

---

## 2. Environment, Tooling & Conventions

- **OS / Shell:** Windows (`PowerShell`)
- **Python Version:** `Python 3.14.8` in local virtual environment `.venv`
- **Dependency Management:** `venv + pip + requirements.txt`
  - **NEVER** run global `pip install`.
  - Always use `.venv\Scripts\python.exe` and `.venv\Scripts\pip.exe`.
  - After installing any new package, run:
    ```powershell
    .venv\Scripts\pip.exe freeze > requirements.txt
    ```
- **Code Layout & Naming Convention:**
  - CLI entrypoints at repo root: `step1.py`, `step2.py`, ... (thin wrappers adding `src/` to `sys.path`).
  - Implementation modules: `src/seikou_translator/step1_capture.py`, `src/seikou_translator/step2_panels.py`, ...
  - Unit & integration tests: `tests/test_step1_capture.py`, `tests/test_step2_panels.py`, ...
- **Verification Command:**
  ```powershell
  $env:PYTHONPATH="src"; .venv\Scripts\python.exe -m pytest -v
  ```
  Run the suite after every change (`tests/test_step1_capture.py` ... `tests/test_step4_translate.py`).
- **Python 3.14 Compatibility Note:**
  Before choosing heavy ML/OCR/inpainting libraries for Steps 3–5 (e.g. PyTorch, PaddlePaddle, ONNX Runtime, LaMa, manga-image-translator), verify whether Windows `cp314` (or `abi3`) wheels exist. Prefer lightweight `onnxruntime` / `opencv` / Vision LLM APIs if PyTorch/PaddlePaddle lacks Python 3.14 wheels.

---

## 3. Current Codebase & Data Contracts

### Files in Repo
- `step1.py`, `src/seikou_translator/step1_capture.py`, `tests/test_step1_capture.py`
  - `enable_windows_dpi_awareness()` + `select_region_interactive()` for DPI-accurate 2-corner cursor selection.
  - `detect_static_vertical_margins()` & `crop_static_vertical_margins()` automatically strip frozen top/bottom window bars (e.g., 41px app title bar) across frames.
  - `find_vertical_overlap()` & `trim_overlapping_frames()` use OpenCV `TM_CCOEFF_NORMED` (top 5 textured bands, `max_overlap_ratio=0.96`, verified by full-overlap `MAE <= 8.0`).
  - `capture_scrolling_region()` scrolls (`wheel` default `1200`, `pagedown`, or `down`) and stops automatically when frames stop changing.
  - `reprocess_captured_dir()` / `--reprocess <dir>` re-runs static crop + overlap trimming on already-captured screenshots.
  - `--run-step2` chains directly into `process_chapter()`.
- `step2.py`, `src/seikou_translator/step2_panels.py`, `tests/test_step2_panels.py`
  - `list_image_files()` uses natural filename sorting (`1.png`, `2.png`, `10.png`).
  - `stitch_images_vertically()` normalizes width via Lanczos and concatenates vertically.
  - `detect_gutter_panels()` splits along horizontal uniform gutters (JPEG-noise-tolerant via row std + 98th percentile diff) and reunites panels split across slice boundaries.
  - `detect_contour_panels()` detects bordered grid panels (`ltr` / `rtl`).
- `README.md`, `requirements.txt`, `.gitignore` (`result/`, `.venv/` are gitignored). Output layout: `result/<chap>/step1/` (trimmed screenshots), `result/<chap>/step2/` (panels + `panels.json`), and each later step writes `result/<chap>/stepN/`.

### Output Schema Contracts

#### Step 1 Output (`<capture_dir>/capture.json`)
Slices are saved as `0001.png`, `0002.png`, ... inside `<capture_dir>`.
```json
{
  "region": [1342, 2, 1012, 1388],
  "captured_frames": 34,
  "saved_slices": 34,
  "static_crop": { "top": 41, "bottom": 0 },
  "overlaps": [1043, 1210, "..."],
  "scroll_method": "wheel",
  "files": ["0001.png", "0002.png", "..."]
}
```

#### Step 2 Output (`<panels_dir>/panels.json`)
Panels are saved as `panel_001.png`, `panel_002.png`, ... (plus optional `stitched.png`) inside `<panels_dir>`.
```json
{
  "source_files": ["0001.png", "0002.png", "..."],
  "stitched_size": [1012, 11216],
  "mode": "gutter",
  "panels": [
    {
      "index": 1,
      "filename": "panel_001.png",
      "bbox": [0, 0, 1012, 2342]
    }
  ]
}
```
#### Step 3 Output (`result/<chap>/step3/`)
`selection.json` (`keep`/`drop` lists), `review.json` (`{bubble_id: erase_bool}` from the `--review` window), `manual_erase.json` (`{panel_filename: [{width, points}]}` freehand strokes painted with the brush), cleaned `panel_XXX.png`, `script.txt`, `debug/*.jpg`, and `dialogues.json`:
```json
{
  "source_dir": "result/chap407/step2",
  "panels": [
    {
      "index": 1, "filename": "panel_003.png", "source": "panel_003.png", "size": [1014, 1246],
      "bubbles": [
        {
          "id": "p003_b01", "type": "bubble", "text": "宋爵爷，那是个天阶高手，...", "translation": "",
          "vertical": false, "bbox": [x, y, w, h], "text_bbox": [x, y, w, h],
          "polygon": [[x, y], "..."], "fill_color": [255, 255, 255], "erased": true,
          "lines": [{ "text": "宋爵爷，那是个", "score": 0.998, "polygon": [[x, y], "..."] }]
        }
      ]
    }
  ]
}
```
`type`: `bubble` / `box` (repainted with `fill_color` when erased), `sfx` / `text` (on artwork; kept by default, inpainted if the user marks them for erasing). `erased` reflects the user's review decision.

#### Step 4 Output (`result/<chap>/step4/`)
Only bubbles with `erased: true` are translated/reviewed. `translations.json` = Step 3 `dialogues.json` plus per-bubble `translation`, `engine` (`ollama:<model>` / `google`), `reviewed` (true after the user saved it in the review window). Re-runs keep existing translations whose `id` + `text` match (`--retranslate` to redo). `script.txt` lists source + translation. Config: `TRANSLATE_ENGINE` (auto/ollama/google), `OLLAMA_MODEL` / `OLLAMA_HOST` / `OLLAMA_CHUNK` via env or `.env` (gitignored), glossary `assets/glossary.txt`.

#### Step 5 Output (`result/<chap>/step5/`)
Typeset `panel_XXX.png`, `chapter.jpg` (or `chapter_NN.jpg` chunks of 60000 px), `layout.json` (`font`, per panel `texts[]` with `id`, `size`, `box`, `lines`, `overflow`, `rotation`, `color`), `overrides.json` (`{id: {size?, dx, dy, line_spacing?, width?, height?, rotation?, color?}}` from the adjust window; rotation is in degrees, positive = clockwise; color is `#rrggbb`), `free_texts.json` (`{panel_filename: [{id, text, bbox}]}` for user-inserted free text), `style.json` (`{"font": path, "line_spacing": 1.18, "panel_fonts": {panel_filename: path}}`; global font chosen in the window's font box, which lists installed Windows/user fonts that pass a Vietnamese-glyph check). Font priority: `--font` > `style.json` > first file in `assets/fonts/` > `C:/Windows/Fonts/seguisb.ttf`.

#### Step 6 Output (`result/<chap>/step6/`)
`chapter.jpg` (no panels/cuts) or `chapter_01.jpg`, `chapter_02.jpg`, ... pages, plus `cuts.json` (`{"height": px, "cuts": [all rows], "extra_cuts": [user cuts], "parts": n, "panel_boundaries": [rows]}`; every panel edge is a page break, and `extra_cuts` split a panel further). The chapter image is cropped in memory; `run.bat` always passes `--review` so extra cuts can be picked by hand (the yellow guide follows the mouse; left-click the image/ruler to add an extra cut at that row, right-click to remove the nearest one). `--split-every N` splits any panel longer than N px so every page is <= N px. For JPG/WebP output, pages taller than the format limit (60,000 px for JPG) get extra automatic cuts, and those cuts are saved in `cuts.json` too.

> **Note for Step 3+:** Sample real-world data (gitignored, local only) lives under `result/<chap>/` (produced by `run.bat`). Use a chapter's `result/<chap>/step2/` (panels with speech bubbles, narration boxes, vertical/horizontal Chinese text, SFX) as a real test fixture when developing Step 3, and write Step 3 output to `result/<chap>/step3/`.

---

## 4. User Preferences & Practical Notes

- **Language:** The user communicates in **Vietnamese** — respond concisely in Vietnamese.
- **run.bat elevation:** at startup it prompts "F5 = Administrator / any other key = normal"; F5 relaunches itself through `Start-Process -Verb RunAs` (needed for Androws, which runs elevated). `SEIKOU_NO_ADMIN=1` forces normal mode (skips the prompt) because elevated apps may not receive the Vietnamese IME; when started from a VS Code terminal, run.bat defaults to normal.
- **VS Code F5:** `.vscode/launch.json` has two configs: **Run Seikou Translator (Normal - Vietnamese IME)** (default, runs `tools/run_as_admin.ps1 -NoAdmin`) and **Run Seikou Translator (Administrator - Androws)** (UAC via the same script). The script starts `run.bat` in its own console window and sets `SEIKOU_NO_ADMIN=1` in normal mode. When `run.bat` itself is the active editor, the Batch Runner extension's F5 starts the batch in the integrated terminal; run.bat detects VS Code and stays non-admin. `powershell -File tools/run_as_admin.ps1 -NoAdmin -DryRun` prints the command without launching.
- **Step 1 Defaults & Region:**
  - Default `--scroll-amount` is `1200` (recently doubled from `600` per user request).
  - User's tested capture region excluding the 41px Tencent Comic window header is `--region 1342 43 1012 1347`.
- **Next Suggested Task (Step 3):**
  - Input: `result/<chap>/step2` (reading `panels.json` + `panel_*.png`).
  - Goal: Detect text regions & speech bubbles; inside white/uniform speech bubbles, fill cleanly with bubble background color to preserve bubble borders 100%; for text/SFX directly over artwork, use inpainting; export cleaned panels + detected text bounding boxes/masks JSON for Step 4.
