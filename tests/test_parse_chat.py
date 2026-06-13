import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from parse_chat import parse_whatsapp_export, build_dataset


SAMPLE = Path(__file__).parent / "sample_chat.txt"


def test_parse_counts():
    msgs = parse_whatsapp_export(str(SAMPLE))
    assert len(msgs) == 332, f"expected 332 messages (system filtered), got {len(msgs)}"


def test_parse_authors():
    msgs = parse_whatsapp_export(str(SAMPLE))
    authors = set(m["author"] for m in msgs)
    assert "Ala" in authors
    assert "Jan" in authors


def test_parse_skips_system():
    msgs = parse_whatsapp_export(str(SAMPLE))
    for m in msgs:
        assert "end-to-end encrypted" not in m["text"].lower()


def test_parse_text_content():
    msgs = parse_whatsapp_export(str(SAMPLE))
    first = msgs[0]
    assert first["author"] == "Ala"
    assert "Hej, co słychać" in first["text"]


def test_parse_multi_word_author():
    chat = "12.01.2026 10:00 - Jan Kowalski: test\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(chat)
        p = f.name
    msgs = parse_whatsapp_export(p)
    Path(p).unlink()
    assert len(msgs) == 1
    assert msgs[0]["author"] == "Jan Kowalski"


def test_parse_date_formats():
    chat = "1.1.2026 9:05 - Ala: test\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(chat)
        p = f.name
    msgs = parse_whatsapp_export(p)
    Path(p).unlink()
    assert len(msgs) == 1
    assert "2026-01-01" in msgs[0]["timestamp"]


def test_parse_multiline():
    chat = "12.01.2026 10:00 - Ala: pierwsza linia\ndruga linia\ntrzecia\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(chat)
        p = f.name
    msgs = parse_whatsapp_export(p)
    Path(p).unlink()
    assert len(msgs) == 1
    assert "pierwsza linia" in msgs[0]["text"]
    assert "trzecia" in msgs[0]["text"]


def test_build_dataset_filters_persona():
    msgs = parse_whatsapp_export(str(SAMPLE))
    ds = build_dataset(msgs, "Jan", context_window=5, min_context=1)
    for item in ds:
        assert "Ala" in item["instruction"] or "Jan" in item["instruction"]


def test_build_dataset_output_is_jan():
    msgs = parse_whatsapp_export(str(SAMPLE))
    ds = build_dataset(msgs, "Jan", context_window=5, min_context=0)
    for item in ds:
        assert item["output"] != ""


def test_build_dataset_min_context():
    msgs = parse_whatsapp_export(str(SAMPLE))
    ds = build_dataset(msgs, "Jan", context_window=3, min_context=3)
    assert len(ds) > 0
    for item in ds:
        assert item["instruction"].count("\n") + 1 >= 3


def test_build_dataset_context_window():
    msgs = parse_whatsapp_export(str(SAMPLE))
    ds = build_dataset(msgs, "Jan", context_window=2, min_context=0)
    for item in ds:
        lines = item["instruction"].split("\n")
        assert len(lines) <= 2


def test_build_dataset_roundtrip_jsonl():
    msgs = parse_whatsapp_export(str(SAMPLE))
    ds = build_dataset(msgs, "Ala", context_window=4, min_context=0)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        for item in ds:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        p = f.name
    recovered = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            recovered.append(json.loads(line))
    Path(p).unlink()
    assert len(recovered) == len(ds)
    assert recovered[0]["output"] == ds[0]["output"]
