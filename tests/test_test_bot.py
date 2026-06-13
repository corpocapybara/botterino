import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from test_bot import export_html


SAMPLE = Path(__file__).parent / "sample_chat.txt"


def test_export_html_creates_file():
    log = [
        {
            "index": 0,
            "timestamp": "2026-01-12T09:15",
            "interlocutor_message": "Hej",
            "bot_reply": "Siema",
            "alarm": False,
        },
        {
            "index": 1,
            "timestamp": "2026-01-12T09:20",
            "interlocutor_message": "Mam sprawe",
            "bot_reply": "Mow",
            "alarm": True,
        },
    ]
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as f:
        out = f.name
    try:
        export_html(log, "Ala", "Jan", out)
        html = Path(out).read_text(encoding="utf-8")
        assert "<html" in html
        assert "Hej" in html
        assert "Mam sprawe" in html
        assert "ALARM" in html
        assert "Siema" in html
        assert "Ala" in html
        assert "Jan" in html
        assert "Liczba tur" in html
        assert "</html>" in html
    finally:
        Path(out).unlink(missing_ok=True)


def test_export_html_empty_log():
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as f:
        out = f.name
    try:
        export_html([], "A", "B", out)
        html = Path(out).read_text(encoding="utf-8")
        assert "0" in html
        assert "0" in html
    finally:
        Path(out).unlink(missing_ok=True)


def test_export_html_no_alarm():
    log = [{"index": 0, "timestamp": "", "interlocutor_message": "test", "bot_reply": "ok", "alarm": False}]
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as f:
        out = f.name
    try:
        export_html(log, "X", "Y", out)
        html = Path(out).read_text(encoding="utf-8")
        assert "ALARM" not in html
    finally:
        Path(out).unlink(missing_ok=True)
