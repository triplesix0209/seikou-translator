"""Convenience CLI entrypoint for Step 2 (stitch & split panels)."""

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from seikou_translator.step2_panels import main

if __name__ == "__main__":
    raise SystemExit(main())
