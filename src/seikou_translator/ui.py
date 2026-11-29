"""Small Tkinter helpers shared by the review windows."""

from __future__ import annotations

from typing import Any


def _apply_center(canvas: Any, state: dict[str, Any]) -> None:
    content_w, content_h = state["content_size"]
    width = max(1, canvas.winfo_width())
    new_ox = max(0, (width - content_w) // 2)
    shift = new_ox - state.get("ox", 0)
    if shift:
        canvas.move("all", shift, 0)
    state["ox"] = new_ox
    canvas.configure(scrollregion=(0, 0, max(width, content_w), content_h))


def place_centered(canvas: Any, state: dict[str, Any], content_w: int, content_h: int) -> None:
    """Call right after redrawing everything at x=0: shifts it so it is horizontally centred.

    The shift is kept in ``state["ox"]``; subtract it when mapping clicks to image coords.
    """
    canvas.update_idletasks()
    state["content_size"] = (content_w, content_h)
    state["ox"] = 0  # freshly drawn items sit at x=0
    _apply_center(canvas, state)


def bind_recenter(canvas: Any, state: dict[str, Any]) -> None:
    """Keep the content centred when the window is resized."""

    def _on_configure(_event: Any) -> None:
        if state.get("content_size"):
            _apply_center(canvas, state)

    canvas.bind("<Configure>", _on_configure, add="+")
