"""Tests for Step 4: translation bookkeeping (engines are faked, no network)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from seikou_translator.step4_translate import (
    load_dotenv,
    load_entries,
    load_glossary,
    main,
    merge_previous,
    translate_document,
    write_outputs,
)


def _doc() -> dict:
    return {
        "source_dir": "step2",
        "panels": [
            {
                "index": 1, "filename": "panel_001.png", "source": "panel_001.png",
                "bubbles": [
                    {"id": "p001_b01", "type": "bubble", "text": "你好", "translation": "", "erased": True},
                    {"id": "p001_b02", "type": "sfx", "text": "呼", "translation": "", "erased": False},
                ],
            },
            {"index": 2, "filename": "panel_004.png", "source": "panel_004.png", "bubbles": []},
            {
                "index": 3, "filename": "panel_005.png", "source": "panel_005.png",
                "bubbles": [{"id": "p005_b01", "type": "bubble", "text": "再见", "translation": "", "erased": True}],
            },
        ],
    }


def test_translate_document_uses_fallback_for_missing_items() -> None:
    doc = _doc()

    def primary(entries):
        return {e["id"]: f"P:{e['text']}" for e in entries if e["id"] != "p005_b01"}

    def fallback(entries):
        return {e["id"]: f"F:{e['text']}" for e in entries}

    count = translate_document(doc, primary, "ollama", fallback, "google", log_fn=None)
    got = {e["id"]: (e["translation"], e["engine"], e["reviewed"]) for e in load_entries(doc)}
    assert count == 2
    assert got == {
        "p001_b01": ("P:你好", "ollama", False),
        "p005_b01": ("F:再见", "google", False),
    }
    # The SFX that Step 3 kept on the image is not translated.
    assert doc["panels"][0]["bubbles"][1]["translation"] == ""


def test_primary_crash_falls_back_entirely() -> None:
    doc = _doc()

    def broken(_entries):
        raise RuntimeError("HTTP 403")

    count = translate_document(doc, broken, "ollama", lambda es: {e["id"]: "x" for e in es}, "google", log_fn=None)
    assert count == 2
    assert {e["engine"] for e in load_entries(doc)} == {"google"}


def test_merge_previous_keeps_edits_unless_source_changed() -> None:
    previous = _doc()
    entries = load_entries(previous)
    entries[0].update(translation="Xin chào", engine="ollama", reviewed=True)
    entries[1].update(translation="Tạm biệt", engine="google", reviewed=False)

    doc = _doc()
    load_entries(doc)[1]["text"] = "再见吧"  # OCR text changed -> must be translated again
    merge_previous(doc, previous)
    merged = {e["id"]: e for e in load_entries(doc)}
    assert merged["p001_b01"]["translation"] == "Xin chào" and merged["p001_b01"]["reviewed"] is True
    assert merged["p005_b01"]["translation"] == ""

    calls = []
    translate_document(doc, lambda es: calls.extend(e["id"] for e in es) or {}, "g", log_fn=None)
    assert sorted(calls) == ["p005_b01"]


def test_write_outputs_and_cli_with_google_stub(tmp_path: Path, monkeypatch) -> None:
    step3 = tmp_path / "step3"
    step3.mkdir()
    (step3 / "dialogues.json").write_text(json.dumps(_doc(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setattr(
        "seikou_translator.step4_translate.google_translate_text", lambda text, **_k: f"vi({text})"
    )
    monkeypatch.setattr("seikou_translator.step4_translate.time.sleep", lambda _s: None)
    for var in ("TRANSLATE_ENGINE", "OLLAMA_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(var, raising=False)
    # Ollama is the default engine; with no Ollama server running, auto falls back to Google.
    monkeypatch.setattr("seikou_translator.step4_translate.ollama_models", lambda *_a, **_k: None)

    assert main([str(step3)]) == 0
    out = tmp_path / "step4"
    saved = json.loads((out / "translations.json").read_text(encoding="utf-8"))
    assert [e["translation"] for e in load_entries(saved)] == ["vi(你好)", "vi(再见)"]
    assert saved["panels"][0]["bubbles"][1]["translation"] == ""
    script = (out / "script.txt").read_text(encoding="utf-8")
    assert "[p001_b01] (bubble) 你好\n    -> vi(你好) (draft)" in script
    assert "panel_004" not in script and "呼" not in script

    # Edited translations survive a second run.
    saved["panels"][0]["bubbles"][0].update(translation="Xin chào", reviewed=True)
    write_outputs(saved, out)
    assert main([str(step3)]) == 0
    again = json.loads((out / "translations.json").read_text(encoding="utf-8"))
    assert load_entries(again)[0]["translation"] == "Xin chào"


def test_dotenv_and_glossary(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / ".env"
    env.write_text('# comment\nSEIKOU_TEST_KEY="abc123"\nEMPTY_LINE_OK=1\n', encoding="utf-8")
    monkeypatch.delenv("SEIKOU_TEST_KEY", raising=False)
    load_dotenv(env)
    assert os.environ["SEIKOU_TEST_KEY"] == "abc123"
    monkeypatch.delenv("SEIKOU_TEST_KEY")
    monkeypatch.delenv("EMPTY_LINE_OK", raising=False)

    gl = tmp_path / "glossary.txt"
    gl.write_text("# names\n宋爵爷 = Tống tước gia\n\n繁缕 = Phồn Lũ\n", encoding="utf-8")
    assert load_glossary(gl) == ["宋爵爷 = Tống tước gia", "繁缕 = Phồn Lũ"]
    assert load_glossary(tmp_path / "missing.txt") == []


def test_parse_translation_list_accepts_wrapped_and_fenced_output() -> None:
    from seikou_translator.step4_translate import _parse_translation_list

    assert _parse_translation_list('{"items": [{"id": "a", "translation": " Xin chào "}]}') == {"a": "Xin chào"}
    assert _parse_translation_list('```json\n[{"id": "b", "translation": "Tạm biệt"}]\n```') == {"b": "Tạm biệt"}


def test_ollama_fn_chunks_and_sends_schema(monkeypatch) -> None:
    from seikou_translator import step4_translate as s4

    calls = []

    def fake_post(url, payload, headers, timeout=120):
        calls.append((url, payload))
        items = json.loads(payload["messages"][0]["content"].split("Items:\n", 1)[1].rsplit("\nReturn JSON", 1)[0])
        vi = {"你好": "Xin chào", "再见": "Tạm biệt"}
        return {"message": {"content": json.dumps({"items": [{"id": i["id"], "translation": vi[i["text"]]} for i in items]})}}

    monkeypatch.setattr(s4, "_post_json", fake_post)
    fn = s4.make_ollama_fn("qwen-test", host="http://h:1/", glossary=["你 = ngươi"], chunk_size=1, log_fn=None)
    out = fn([{"id": "x", "type": "bubble", "text": "你好"}, {"id": "y", "type": "box", "text": "再见"}])
    assert out == {"x": "Xin chào", "y": "Tạm biệt"}
    assert len(calls) == 2
    url, payload = calls[0]
    assert url == "http://h:1/api/chat"
    assert payload["model"] == "qwen-test" and payload["think"] is False and payload["stream"] is False
    assert "items" in payload["format"]["properties"]
    assert "你 = ngươi" in payload["messages"][0]["content"]


def test_ollama_models_returns_none_when_server_is_down() -> None:
    from seikou_translator.step4_translate import ollama_models

    assert ollama_models("http://127.0.0.1:9", timeout=0.5) is None


def test_auto_engine_prefers_running_ollama(tmp_path: Path, monkeypatch) -> None:
    from seikou_translator import step4_translate as s4

    step3 = tmp_path / "step3"
    step3.mkdir()
    (step3 / "dialogues.json").write_text(json.dumps(_doc(), ensure_ascii=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for var in ("TRANSLATE_ENGINE", "OLLAMA_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(s4, "ollama_models", lambda *_a, **_k: ["other:7b"])
    seen = {}

    def fake_ollama(model, **kwargs):
        seen["model"] = model
        return lambda entries: {e["id"]: "O:" + e["text"] for e in entries}

    monkeypatch.setattr(s4, "make_ollama_fn", fake_ollama)
    assert s4.main([str(step3)]) == 0
    saved = json.loads((tmp_path / "step4" / "translations.json").read_text(encoding="utf-8"))
    assert seen["model"] == "other:7b"  # default model missing -> first installed one
    assert [(e["translation"], e["engine"]) for e in load_entries(saved)] == [
        ("O:你好", "ollama:other:7b"), ("O:再见", "ollama:other:7b")]


def test_ollama_fix_pass_retranslates_lines_with_leftover_chinese(monkeypatch) -> None:
    from seikou_translator import step4_translate as s4

    prompts = []

    def fake_post(url, payload, headers, timeout=120):
        prompt = payload["messages"][0]["content"]
        prompts.append(prompt)
        if prompt.startswith("You are a professional translator of Chinese manhua into Vietnamese.\nThe draft"):
            items = [{"id": "a", "translation": "Tam thái gia, phía trên trông cả vào ngài!"}]
        else:
            items = [{"id": "a", "translation": "Tam Thái爷, việc phía trên đã giao cho ngài rồi!"},
                     {"id": "b", "translation": "Chém!"}]
        return {"message": {"content": json.dumps({"items": items}, ensure_ascii=False)}}

    monkeypatch.setattr(s4, "_post_json", fake_post)
    fn = s4.make_ollama_fn("m", log_fn=None)
    out = fn([{"id": "a", "type": "bubble", "text": "三太爷，上面就交给您了！"},
              {"id": "b", "type": "bubble", "text": "斩！"}])
    assert out == {"a": "Tam thái gia, phía trên trông cả vào ngài!", "b": "Chém!"}
    assert len(prompts) == 2
    assert "[b] 斩！ => Chém!" in prompts[1]  # good lines are sent as context
    assert '"draft": "Tam Thái爷' in prompts[1]


def test_ollama_drops_lines_that_stay_chinese(monkeypatch) -> None:
    from seikou_translator import step4_translate as s4

    def fake_post(url, payload, headers, timeout=120):
        return {"message": {"content": json.dumps({"items": [{"id": "a", "translation": "Tam 爷"}]},
                                                  ensure_ascii=False)}}

    monkeypatch.setattr(s4, "_post_json", fake_post)
    out = s4.make_ollama_fn("m", log_fn=None)([{"id": "a", "type": "bubble", "text": "三太爷"}])
    assert out == {}  # left to the Google fallback / reviewer instead of keeping mixed text
    assert s4.has_cjk("Tam 爷") and not s4.has_cjk("Tam thái gia!")
