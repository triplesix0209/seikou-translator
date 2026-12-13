"""Step 4: rough-translate Step 3 dialogue (local Ollama, Google Translate free as fallback), then review & edit."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from seikou_translator.ui import bind_recenter, place_centered

TRANSLATIONS_FILE = "translations.json"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
ENGINES = ("auto", "ollama", "google")

Entry = dict[str, Any]
TranslateFn = Callable[[list[Entry]], dict[str, str]]  # entries -> {id: translation}


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader (KEY=VALUE lines); existing environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_glossary(path: Path | None) -> list[str]:
    """Glossary lines like '宋爵爷 = Tống tước gia' (blank lines / # comments ignored)."""
    if path is None or not path.exists():
        return []
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 120) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #


def google_translate_text(text: str, source: str = "zh-CN", target: str = "vi", timeout: float = 20) -> str:
    """Translate one string with the free (unofficial) Google Translate endpoint."""
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={source}&tl={target}&dt=t"
    body = urllib.parse.urlencode({"q": text}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()


def make_google_fn(target: str = "vi", delay: float = 0.15, log_fn: Callable[[str], None] | None = print) -> TranslateFn:
    def _translate(entries: list[Entry]) -> dict[str, str]:
        out: dict[str, str] = {}
        for i, entry in enumerate(entries, start=1):
            for attempt in range(3):
                try:
                    out[entry["id"]] = google_translate_text(entry["text"], target=target)
                    break
                except (urllib.error.URLError, TimeoutError, ValueError, IndexError) as exc:
                    if attempt == 2:
                        if log_fn is not None:
                            log_fn(f"  [!] Google failed for {entry['id']}: {exc}")
                    else:
                        time.sleep(1.0 + attempt)
            if log_fn is not None and i % 10 == 0:
                log_fn(f"  Google: {i}/{len(entries)}")
            time.sleep(delay)
        return out

    return _translate


FIX_PROMPT = """You are a professional translator of Chinese manhua into Vietnamese.
The draft translations below still contain Chinese characters or are empty. Rewrite each of them as
natural, fully Vietnamese text: no Chinese characters at all; names and titles in Sino-Vietnamese
(Hán Việt), e.g. 三太爷 = Tam thái gia, 少爷 = thiếu gia. Keep the meaning and the tone.
{glossary}
Context (nearby lines of the same chapter, already translated):
{context}

Fix these items (return one object per id):
{items}
"""

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def has_cjk(text: str) -> bool:
    """True if the text still contains Chinese characters (an incomplete translation)."""
    return bool(CJK_RE.search(text or ""))


TRANSLATE_PROMPT = """You are a professional translator of Chinese manhua (comics) into natural, fluent Vietnamese.
Translate every item of the JSON list below. Rules:
- Items are in reading order and belong to one chapter; use the surrounding lines as context.
- Keep forms of address and pronouns consistent for each character (choose Vietnamese pronouns that
  fit the genre and the relationship, e.g. ta/ngươi, huynh/đệ, tỷ/muội, ngài, ...).
- Use Sino-Vietnamese (Hán Việt) readings for personal names, place names, ranks and techniques.
- The output must be 100% Vietnamese: NEVER copy any Chinese character (汉字) into a translation.
  Convert every name and title completely, e.g. 爷 -> gia: 三太爷 = Tam thái gia, 少爷 = thiếu gia,
  老爷 = lão gia, 王爷 = vương gia; 大人 = đại nhân, 前辈 = tiền bối, 师父 = sư phụ, 师兄 = sư huynh,
  公子 = công tử, 小姐 = tiểu thư, 陛下 = bệ hạ, 殿下 = điện hạ.
- Translate the meaning naturally, not word by word (e.g. 交给您了 = "trông cả vào ngài", 少废话 = "bớt nói nhảm").
- Keep it short enough to fit a speech bubble; keep the tone (shouting, questions, ellipses).
- type "sfx": give a short Vietnamese onomatopoeia or a 1-2 word meaning.
- type "box": narration / caption style.
- Do not add notes or explanations. Return ONLY JSON: a list of {"id": ..., "translation": ...}
  with exactly one object per input id.
{glossary}
Items:
{items}
"""


def _parse_translation_list(text: str) -> dict[str, str]:
    """Parse '[{"id":..,"translation":..}]' (or an object wrapping such a list) from model output."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1 :] if "\n" in text else text
    start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
    if start > 0:
        text = text[start:]
    data = json.loads(text)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return {
        str(o["id"]): str(o.get("translation", "")).strip()
        for o in data
        if isinstance(o, dict) and "id" in o
    }


def ollama_models(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 1.5) -> list[str] | None:
    """Installed Ollama model names, or None if the server is not reachable."""
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name", "")) for m in data.get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def make_ollama_fn(
    model: str = DEFAULT_OLLAMA_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    glossary: list[str] | None = None,
    chunk_size: int = 40,
    num_ctx: int = 16384,
    think: bool = False,
    timeout: float = 600,
    log_fn: Callable[[str], None] | None = print,
) -> TranslateFn:
    """Translate with a local Ollama model (chunked), returning {id: translation}.

    think=True turns on the model's reasoning mode (~6x slower, fewer meaning errors); num_ctx is large
    enough for the prompt, the reasoning and the JSON answer of a 40-line chunk.
    """
    url = host.rstrip("/") + "/api/chat"
    glossary_text = ""
    if glossary:
        glossary_text = "- Always use this glossary (Chinese = Vietnamese):\n" + "\n".join(
            f"  {line}" for line in glossary
        )
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "translation": {"type": "string"}},
                    "required": ["id", "translation"],
                },
            }
        },
        "required": ["items"],
    }

    def _call(items: list[dict[str, str]], prompt: str | None = None) -> dict[str, str]:
        if prompt is None:
            prompt = TRANSLATE_PROMPT.replace("{glossary}", glossary_text).replace(
                "{items}", json.dumps(items, ensure_ascii=False, indent=1)
            )
        prompt += '\nReturn JSON as {"items": [{"id": ..., "translation": ...}, ...]}.'
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # Thinking (qwen3...) is ~6x slower but gets long/ambiguous lines right more often.
            "think": think,
            "format": schema,
            "options": {"temperature": 0.2, "num_ctx": num_ctx},
        }
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                data = _post_json(url, payload, {}, timeout=timeout)
                return _parse_translation_list(data["message"]["content"])
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                last_exc = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code == 400 and "think" in detail:
                    payload.pop("think", None)  # model / old server without thinking support
                    continue
                if exc.code == 404:
                    last_exc = RuntimeError(f"model '{model}' not found - run: ollama pull {model}")
                    break
            except urllib.error.URLError as exc:
                last_exc = RuntimeError(f"cannot reach Ollama at {host} ({exc.reason}) - is Ollama running?")
                break
            except (TimeoutError, KeyError, ValueError) as exc:
                last_exc = exc
            time.sleep(1.0)
        raise RuntimeError(f"Ollama request failed: {last_exc}")

    def _fix(items: list[dict[str, str]], got: dict[str, str]) -> None:
        """Second pass for lines that came back empty or still containing Chinese characters."""
        bad = [it for it in items if not got.get(it["id"]) or has_cjk(got[it["id"]])]
        if not bad:
            return
        if log_fn is not None:
            log_fn(f"  Ollama: fixing {len(bad)} line(s) with leftover Chinese / no answer...")
        context = "\n".join(
            f"[{it['id']}] {it['text']} => {got[it['id']]}" for it in items
            if got.get(it["id"]) and not has_cjk(got[it["id"]])
        ) or "(none)"
        fix_items = [{**it, "draft": got.get(it["id"], "")} for it in bad]
        prompt = (
            FIX_PROMPT.replace("{glossary}", glossary_text)
            .replace("{context}", context)
            .replace("{items}", json.dumps(fix_items, ensure_ascii=False, indent=1))
        )
        try:
            fixed = _call(fix_items, prompt)
        except RuntimeError as exc:
            fixed = {}
            if log_fn is not None:
                log_fn(f"  [!] fix pass failed: {exc}")
        for it in bad:
            new = fixed.get(it["id"], "")
            if new and not has_cjk(new):
                got[it["id"]] = new
            else:
                got.pop(it["id"], None)  # still broken: leave it to the fallback / the reviewer

    def _translate(entries: list[Entry]) -> dict[str, str]:
        out: dict[str, str] = {}
        for start in range(0, len(entries), chunk_size):
            chunk = entries[start : start + chunk_size]
            items = [{"id": e["id"], "type": e["type"], "text": e["text"]} for e in chunk]
            if log_fn is not None:
                log_fn(f"  Ollama ({model}): items {start + 1}-{start + len(chunk)} / {len(entries)}")
            try:
                got = _call(items)
            except RuntimeError as exc:
                if not out:
                    raise  # nothing worked: let the caller report it and fall back
                if log_fn is not None:
                    log_fn(f"  [!] {exc}")  # keep earlier chunks; missing ids fall back to Google
                continue
            _fix(items, got)
            out.update(got)
        return out

    return _translate


# --------------------------------------------------------------------------- #
# Translation pipeline
# --------------------------------------------------------------------------- #


def is_translatable(bubble: Entry) -> bool:
    """Only text that Step 3 erased from the image needs a translation."""
    return bool(bubble.get("erased", True)) and bool(str(bubble.get("text", "")).strip())


def load_entries(doc: dict[str, Any]) -> list[Entry]:
    """Text regions erased in Step 3 (the ones to translate), in reading order."""
    return [b for p in doc.get("panels", []) for b in p.get("bubbles", []) if is_translatable(b)]


def merge_previous(doc: dict[str, Any], previous: dict[str, Any] | None) -> None:
    """Carry over translations / review flags from an earlier Step 4 run (matched by id + text)."""
    if not previous:
        return
    old = {b["id"]: b for b in load_entries(previous)}
    for entry in load_entries(doc):
        prev = old.get(entry["id"])
        if prev and prev.get("text") == entry.get("text") and prev.get("translation"):
            entry["translation"] = prev["translation"]
            entry["engine"] = prev.get("engine", "")
            entry["reviewed"] = bool(prev.get("reviewed", False))


def translate_document(
    doc: dict[str, Any],
    primary: TranslateFn,
    primary_name: str,
    fallback: TranslateFn | None = None,
    fallback_name: str = "",
    retranslate: bool = False,
    log_fn: Callable[[str], None] | None = print,
) -> int:
    """Fill missing translations in place; returns how many entries were translated."""
    todo = [e for e in load_entries(doc) if retranslate or not e.get("translation")]
    if not todo:
        if log_fn is not None:
            log_fn("  Everything is already translated (use --retranslate to redo).")
        return 0
    done: dict[str, str] = {}
    engine_of: dict[str, str] = {}
    try:
        done = primary(todo)
        engine_of = {k: primary_name for k in done}
    except Exception as exc:  # noqa: BLE001 - report and fall back
        if log_fn is not None:
            log_fn(f"  [!] {primary_name} failed: {exc}")
    missing = [e for e in todo if not done.get(e["id"])]
    if missing and fallback is not None:
        if log_fn is not None:
            log_fn(f"  Falling back to {fallback_name} for {len(missing)} entries...")
        extra = fallback(missing)
        done.update(extra)
        engine_of.update({k: fallback_name for k in extra})
    count = 0
    for entry in todo:
        text = done.get(entry["id"], "")
        if text:
            entry["translation"] = text
            entry["engine"] = engine_of.get(entry["id"], "")
            entry["reviewed"] = False
            count += 1
    return count


def write_outputs(doc: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / TRANSLATIONS_FILE).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    lines: list[str] = []
    for panel in doc.get("panels", []):
        entries = [b for b in panel.get("bubbles", []) if is_translatable(b)]
        if not entries:
            continue
        lines.append(f"# {panel.get('source', panel.get('filename'))}")
        for b in entries:
            mark = "" if b.get("reviewed") else " (draft)"
            lines.append(f"[{b['id']}] ({b['type']}) {b['text']}")
            lines.append(f"    -> {b.get('translation', '')}{mark}")
        lines.append("")
    (output_dir / "script.txt").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Review window
# --------------------------------------------------------------------------- #


def _readonly_key(event: Any) -> str | None:
    """Block typing in a Text widget but keep selection, copy and navigation keys."""
    ctrl = bool(event.state & 0x0004)
    if ctrl and event.keysym.lower() in {"c", "a", "insert"}:
        if event.keysym.lower() == "a":
            event.widget.tag_add("sel", "1.0", "end-1c")
            return "break"
        return None
    if event.keysym in {"Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next",
                        "Shift_L", "Shift_R", "Control_L", "Control_R", "Tab"}:
        return None
    return "break"


def review_translations_gui(
    doc: dict[str, Any],
    images_dir: Path,
    max_display_width: int = 640,
    translators: list[tuple[str, str, TranslateFn]] | None = None,
) -> bool:
    """Edit translations panel by panel. Returns False if cancelled (edits discarded).

    translators: extra engines as (button label, engine name, TranslateFn), e.g.
    ("Ollama", "ollama:qwen3.5:9b", fn). Each line gets a button per engine: the whole panel is sent
    as context but only that line is replaced. Calls run in a background thread.
    """
    import queue
    import threading
    import tkinter as tk
    from PIL import Image, ImageTk

    pages = [p for p in doc.get("panels", []) if any(is_translatable(b) for b in p["bubbles"])]
    if not pages:
        return True

    root = tk.Tk()
    root.configure(bg="#222")
    root.geometry("1360x920")
    state: dict[str, Any] = {"page": 0, "photo": None, "ok": False, "selected": None, "scale": 1.0}
    editors: dict[str, tk.Text] = {}
    engine_labels: dict[str, tk.Label] = {}
    translators = list(translators or [])
    results: "queue.Queue[tuple[int, dict[str, str] | None, str, str]]" = queue.Queue()
    busy: dict[str, Any] = {"jobs": 0}

    tk.Label(
        root,
        text="Edit the Vietnamese text   |   click a region to jump to its line   |   "
        "Left/Right = prev/next panel (Alt+Left/Right while typing)   |   Ctrl+S = save & finish   |   Esc = cancel",
        bg="#222",
        fg="#ddd",
        font=("Segoe UI", 10),
    ).pack(side="top", fill="x", pady=4)

    body = tk.Frame(root, bg="#222")
    body.pack(side="top", fill="both", expand=True)
    left = tk.Frame(body, bg="#222")
    left.pack(side="left", fill="both", expand=True)
    canvas = tk.Canvas(left, bg="#111", highlightthickness=0)
    vbar = tk.Scrollbar(left, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vbar.set)
    vbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120) * 3, "units"))
    bind_recenter(canvas, state)
    canvas.bind("<Button-1>", lambda _e: root.focus_set(), add="+")

    right = tk.Frame(body, bg="#222", width=620)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    title = tk.Label(right, bg="#222", fg="#fff", font=("Segoe UI", 11, "bold"), anchor="w", justify="left")
    title.pack(side="top", fill="x", padx=8, pady=(4, 6))
    panel_bar = tk.Frame(right, bg="#222")
    panel_bar.pack(side="top", fill="x", padx=8, pady=(0, 4))
    status = tk.Label(panel_bar, bg="#222", fg="#fc6", font=("Segoe UI", 9), anchor="w")
    status.pack(side="left", fill="x", expand=True)
    footer = tk.Frame(right, bg="#222")
    footer.pack(side="bottom", fill="x", padx=8, pady=8)

    list_canvas = tk.Canvas(right, bg="#222", highlightthickness=0)
    list_bar = tk.Scrollbar(right, orient="vertical", command=list_canvas.yview)
    list_canvas.configure(yscrollcommand=list_bar.set)
    list_bar.pack(side="right", fill="y")
    list_canvas.pack(side="left", fill="both", expand=True, padx=(8, 0))
    list_frame = tk.Frame(list_canvas, bg="#222")
    list_canvas.create_window((0, 0), window=list_frame, anchor="nw", width=580)
    list_frame.bind("<Configure>", lambda _e: list_canvas.configure(scrollregion=list_canvas.bbox("all")))

    def collect() -> None:
        """Copy editor contents back into the document (marks changed lines as reviewed)."""
        for b in pages[state["page"]]["bubbles"]:
            widget = editors.get(b["id"])
            if widget is None:
                continue
            text = widget.get("1.0", "end").strip()
            b["translation"] = text
            b["reviewed"] = True

    def run_engine(label: str, engine_name: str, fn: TranslateFn, only_id: str) -> None:
        """Retranslate one line with `fn` in a thread (the whole panel is sent as context)."""
        page_idx = state["page"]
        entries = [
            {"id": b["id"], "type": b["type"], "text": b["text"]}
            for b in pages[page_idx]["bubbles"] if is_translatable(b)
        ]
        busy["jobs"] += 1
        status.configure(text=f"{label}: translating {only_id}...")

        def work() -> None:
            try:
                out = fn(entries)
                results.put((page_idx, {only_id: out.get(only_id, "")}, label, engine_name))
            except Exception as exc:  # noqa: BLE001 - show it in the window
                results.put((page_idx, None, f"{label} failed: {exc}", engine_name))

        threading.Thread(target=work, daemon=True).start()

    def poll_results() -> None:
        try:
            while True:
                page_idx, out, label, engine_name = results.get_nowait()
                busy["jobs"] = max(0, busy["jobs"] - 1)
                if out is None:
                    status.configure(text=label)
                    continue
                empty = False
                for b in pages[page_idx]["bubbles"]:
                    if b["id"] not in out:
                        continue
                    text = out[b["id"]].strip()
                    if not text:
                        empty = True
                        continue
                    b["engine"] = engine_name
                    on_screen = page_idx == state["page"]
                    widget = editors.get(b["id"]) if on_screen else None
                    if widget is not None:
                        widget.delete("1.0", "end")
                        widget.insert("1.0", text)
                        head = engine_labels.get(b["id"])
                        if head is not None:
                            head.configure(text=f"{b['id']}  [{b['type']}]  {engine_name}")
                    else:
                        b["translation"] = text  # user already moved to another panel
                if busy["jobs"]:
                    status.configure(text=f"{busy['jobs']} job(s) running...")
                else:
                    status.configure(text=f"{label}: " + ("empty answer - kept the old text" if empty else "done"))
        except queue.Empty:
            pass
        if root.winfo_exists():
            root.after(150, poll_results)

    def draw_regions() -> None:
        canvas.delete("region")
        scale = state["scale"]
        for b in pages[state["page"]]["bubbles"]:
            if not is_translatable(b):
                continue
            pts = [c * scale for p in b.get("polygon", []) for c in p]
            if len(pts) < 6:
                continue
            sel = b["id"] == state["selected"]
            tag = f"reg_{b['id']}"
            canvas.create_polygon(
                pts,
                fill="#ffd400" if sel else "#3af",
                stipple="gray25" if sel else "gray12",
                outline="#ffd400" if sel else "#3af",
                width=3 if sel else 2,
                tags=("region", tag),
            )
            x, y = b["bbox"][0] * scale, b["bbox"][1] * scale
            canvas.create_text(
                x + 2, max(10, y - 10), text=b["id"], anchor="w",
                fill="#ffd400" if sel else "#7cf", font=("Segoe UI", 10, "bold"), tags=("region", tag),
            )
            canvas.tag_bind(tag, "<Button-1>", lambda _e, bid=b["id"]: select(bid, scroll=True))
        canvas.move("region", state.get("ox", 0), 0)  # regions are drawn at x=0, align with the image

    def select(bid: str, scroll: bool = False) -> None:
        state["selected"] = bid
        draw_regions()
        widget = editors.get(bid)
        if scroll and widget is not None:
            root.focus_set()  # keep arrow keys for panel navigation; click the box to edit
            root.update_idletasks()
            y = widget.winfo_y() / max(1, list_frame.winfo_height())
            list_canvas.yview_moveto(max(0.0, y - 0.05))

    def render() -> None:
        page = pages[state["page"]]
        editors.clear()
        engine_labels.clear()
        for child in list_frame.winfo_children():
            child.destroy()

        img_path = images_dir / page.get("source", page["filename"])
        with Image.open(img_path) as img:
            pil = img.convert("RGB")
        w, h = pil.size
        scale = min(1.0, max_display_width / w)
        state["scale"] = scale
        if scale < 1.0:
            pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        canvas.delete("all")
        state["photo"] = ImageTk.PhotoImage(pil)
        canvas.create_image(0, 0, image=state["photo"], anchor="nw")
        place_centered(canvas, state, pil.width, pil.height)
        canvas.yview_moveto(0)

        entries = [b for b in page["bubbles"] if is_translatable(b)]
        reviewed = sum(bool(b.get("reviewed")) for b in entries)
        title.configure(text=f"Panel {state['page'] + 1}/{len(pages)}: {page.get('source')}   ({reviewed}/{len(entries)} reviewed)")
        root.title(f"Step 4 - review translations - panel {state['page'] + 1}/{len(pages)}")

        for b in entries:
            box = tk.Frame(list_frame, bg="#2b2b2b", padx=6, pady=4)
            box.pack(side="top", fill="x", pady=3)
            head = tk.Frame(box, bg="#2b2b2b")
            head.pack(fill="x")
            engine_labels[b["id"]] = tk.Label(
                head, text=f"{b['id']}  [{b['type']}]  {b.get('engine', '')}",
                bg="#2b2b2b", fg="#9cf", font=("Segoe UI", 9, "bold"),
            )
            engine_labels[b["id"]].pack(side="left")
            for label, engine_name, fn in reversed(translators):
                tk.Button(
                    head, text=label, font=("Segoe UI", 8),
                    command=lambda lb=label, en=engine_name, f=fn, bid=b["id"]: run_engine(lb, en, f, bid),
                ).pack(side="right", padx=(0, 4))
            # Source text: read-only but selectable (drag / Ctrl+A, then Ctrl+C), plus a Copy button.
            source = tk.Text(
                box, height=max(1, -(-len(b["text"]) // 26)), wrap="char", font=("Microsoft YaHei UI", 11),
                bg="#2b2b2b", fg="#fff", relief="flat", highlightthickness=0, cursor="xterm",
                selectbackground="#3a6ea5", inactiveselectbackground="#3a6ea5",
            )
            source.insert("1.0", b["text"])
            source.bind("<Key>", _readonly_key)
            source.bind("<<Paste>>", lambda _e: "break")
            source.bind("<<Cut>>", lambda _e: "break")
            source.pack(fill="x", pady=(2, 2))

            def copy_source(text: str = b["text"]) -> None:
                root.clipboard_clear()
                root.clipboard_append(text)

            tk.Button(head, text="Copy", command=copy_source, font=("Segoe UI", 8)).pack(side="right", padx=(0, 4))
            editor = tk.Text(
                box, height=3, wrap="word", font=("Segoe UI", 11), bg="#1b1b1b", fg="#ffe9a8",
                insertbackground="#fff", relief="flat", undo=True,
            )
            editor.insert("1.0", b.get("translation", ""))
            editor.pack(fill="x")
            editor.bind("<FocusIn>", lambda _e, bid=b["id"]: select(bid))
            editors[b["id"]] = editor
        state["selected"] = None
        draw_regions()

    def go(delta: int) -> None:
        new = state["page"] + delta
        if 0 <= new < len(pages):
            collect()
            state["page"] = new
            render()

    def finish(_e: Any = None) -> str:
        collect()
        state["ok"] = True
        root.destroy()
        return "break"

    tk.Button(footer, text="< Prev (Left)", command=lambda: go(-1)).pack(side="left", padx=2)
    tk.Button(footer, text="Next (Right) >", command=lambda: go(1)).pack(side="left", padx=2)
    tk.Button(footer, text="Save & finish (Ctrl+S)", command=finish).pack(side="right", padx=2)

    def arrow(delta: int) -> None:
        # While typing in a translation box the arrows move the cursor instead.
        if root.focus_get() in editors.values():
            return
        go(delta)

    def alt_arrow(delta: int) -> str:
        go(delta)
        return "break"

    root.bind_all("<Left>", lambda _e: arrow(-1))
    root.bind_all("<Right>", lambda _e: arrow(1))
    root.bind_all("<Alt-Left>", lambda _e: alt_arrow(-1))
    root.bind_all("<Alt-Right>", lambda _e: alt_arrow(1))
    root.bind_all("<Prior>", lambda _e: go(-1))
    root.bind_all("<Next>", lambda _e: go(1))
    root.bind_all("<Control-s>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())
    render()
    root.after(50, root.focus_force)
    root.after(150, poll_results)
    root.mainloop()
    return bool(state["ok"])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step 4: rough-translate Step 3 dialogue and review it.")
    parser.add_argument("step3_dir", type=Path, help="Step 3 output directory (dialogues.json).")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output directory (default: sibling 'step4').")
    parser.add_argument(
        "--engine",
        choices=list(ENGINES),
        default=None,
        help="auto = local Ollama if it is running (with a model installed), else Google Translate free "
        "(default: env TRANSLATE_ENGINE or auto).",
    )
    parser.add_argument("--ollama-model", default=None, help=f"Ollama model (default: env OLLAMA_MODEL or {DEFAULT_OLLAMA_MODEL}).")
    parser.add_argument("--ollama-host", default=None, help=f"Ollama server (default: env OLLAMA_HOST or {DEFAULT_OLLAMA_HOST}).")
    parser.add_argument(
        "--ollama-chunk", type=int, default=None,
        help="Lines per Ollama request (default: env OLLAMA_CHUNK or 40; lower it for small models/VRAM).",
    )
    parser.add_argument("--target", default="vi", help="Target language code (default: vi).")
    parser.add_argument(
        "--glossary", type=Path, default=Path("assets/glossary.txt"),
        help="Glossary file for Ollama, lines like '宋爵爷 = Tống tước gia' (default: assets/glossary.txt).",
    )
    parser.add_argument("--retranslate", action="store_true", help="Translate everything again (drops edits).")
    parser.add_argument("--review", action="store_true", help="Open the review window after translating.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    step3_dir: Path = args.step3_dir
    output_dir: Path = args.output or step3_dir.parent / "step4"

    dialogues_path = step3_dir / "dialogues.json"
    if not dialogues_path.exists():
        print(f"{dialogues_path} not found - run Step 3 first.")
        return 1
    doc = json.loads(dialogues_path.read_text(encoding="utf-8"))
    previous_path = output_dir / TRANSLATIONS_FILE
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else None
    if not args.retranslate:
        merge_previous(doc, previous)

    glossary = load_glossary(args.glossary)
    google_fn = make_google_fn(target=args.target)

    # Ollama: is it running, and is the wanted model installed?
    ollama_model = args.ollama_model or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    ollama_host = args.ollama_host or os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST
    if not ollama_host.startswith("http"):
        ollama_host = "http://" + ollama_host  # OLLAMA_HOST is often set as "127.0.0.1:11434"
    installed = ollama_models(ollama_host)
    if installed and ollama_model not in installed and f"{ollama_model}:latest" not in installed:
        print(f"Ollama model '{ollama_model}' is not installed - using {installed[0]} "
              f"(set OLLAMA_MODEL in .env, or run: ollama pull {ollama_model}).")
        ollama_model = installed[0]
    ollama_ok = bool(installed)
    ollama_think = os.environ.get("OLLAMA_THINK", "0").strip().lower() in ("1", "true", "on", "yes")

    engine = (args.engine or os.environ.get("TRANSLATE_ENGINE", "").strip().lower() or "auto")
    if engine not in ENGINES:
        print(f"Unknown TRANSLATE_ENGINE '{engine}' - using auto.")
        engine = "auto"
    if engine == "auto":
        engine = "ollama" if ollama_ok else "google"
        if not ollama_ok:
            why = "is not running" if installed is None else "has no model installed"
            print(f"[Tip] Ollama {why} at {ollama_host} - start Ollama (ollama pull {ollama_model}) "
                  "for better local translation.")
    if engine == "ollama" and not ollama_ok:
        print(f"Ollama is not available at {ollama_host} - using Google Translate free.")
        engine = "google"

    ollama_name = f"ollama:{ollama_model}"

    entries = load_entries(doc)
    print(f"Translating {len(entries)} text regions with {engine}...")
    if engine == "ollama":
        if glossary:
            print(f"  Using glossary: {args.glossary} ({len(glossary)} entries)")
        chunk = args.ollama_chunk or int(os.environ.get("OLLAMA_CHUNK", "0") or 0) or 40
        print(f"  Thinking mode is {'on (slower, better)' if ollama_think else 'off'}.")
        primary = make_ollama_fn(
            ollama_model, host=ollama_host, glossary=glossary, chunk_size=chunk, think=ollama_think)
        count = translate_document(doc, primary, ollama_name, google_fn, "google", args.retranslate)
    else:
        count = translate_document(doc, google_fn, "google", retranslate=args.retranslate)
    write_outputs(doc, output_dir)
    print(f"  {count} new translations saved to {output_dir / TRANSLATIONS_FILE}")

    if args.review:
        images_dir = Path(doc.get("source_dir", step3_dir.parent / "step2"))
        print("Review and edit the translations in the review window...")
        # Per-line "Ollama" button (whole panel sent as context) whenever Ollama is running.
        translators: list[tuple[str, str, TranslateFn]] = []
        if ollama_ok:
            translators.append(("Ollama", ollama_name, make_ollama_fn(
                ollama_model, host=ollama_host, glossary=glossary, chunk_size=200, log_fn=None,
                think=ollama_think)))
            print(f"  Review window: 'Ollama' buttons use {ollama_model}.")
        if review_translations_gui(doc, images_dir, translators=translators):
            write_outputs(doc, output_dir)
            print(f"Review saved to {output_dir}")
        else:
            print("Review cancelled - edits discarded (rough translations are kept).")
            return 1

    total = len(entries)
    reviewed = sum(bool(e.get("reviewed")) for e in load_entries(doc))
    print(f"Step 4 complete: {total} regions, {reviewed} reviewed -> {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
