"""Convenience CLI entrypoint for Step 3 (panel selection, OCR & bubble cleaning)."""

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from seikou_translator.step3_clean import main

if __name__ == "__main__":
    raise SystemExit(main())
