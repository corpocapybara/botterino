import json
import argparse
import requests
import time
from pathlib import Path
from datetime import datetime
from settings_loader import get_settings
from parse_chat import parse_whatsapp_export


def _ollama_chat(messages: list[dict], model: str, temperature: float = 0.7) -> str:
    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


class BotBackend:
    """Abstraction over Ollama or local model_manager."""
    def __init__(self, model: str = "", local_path: str = "", temperature: float = 0.7):
        self.model = model
        self.temperature = temperature
        self._mgr = None
        if local_path:
            from model_manager import BotModelManager
            model_dir = Path(local_path)
            base_file = model_dir / "base_model.txt"
            if not base_file.exists():
                raise FileNotFoundError(f"base_model.txt not found in {local_path}")
            base_model = base_file.read_text("utf-8").strip()
            adapter = str(model_dir / "lora") if (model_dir / "lora").is_dir() else ""
            self._mgr = BotModelManager(base_model, adapter, temperature=temperature)

    def load(self):
        if self._mgr:
            import asyncio
            asyncio.run(self._mgr.ensure_loaded())

    def unload(self):
        if self._mgr:
            self._mgr.unload()

    def generate(self, messages: list[dict]) -> str:
        if self._mgr:
            import asyncio
            async def _gen():
                await self._mgr.ensure_loaded()
                return await self._mgr.generate(messages)
            return asyncio.run(_gen())
        if self.model:
            return _ollama_chat(messages, self.model, self.temperature)
        raise RuntimeError("No backend configured")


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    for fmt in ("%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%S", "%d.%m.%Y, %H:%M"):
        try:
            return datetime.strptime(ts.strip(), fmt)
        except ValueError:
            continue
    return None


def simulate(
    messages: list[dict],
    persona: str,
    interlocutor: str,
    backend: BotBackend,
    start_from: int = 0,
    max_turns: int | None = None,
    context_window: int = 10,
    system_prompt: str | None = None,
    real_time: bool = False,
    max_delay: int = 300,
    burst_gap: int = 120,
) -> list[dict]:
    if system_prompt is None:
        system_prompt = (
            "Jesteś {persona} rozmawiający przez WhatsApp z {interlocutor}. "
            "Odpowiadasz naturalnie, w swoim stylu, dokładnie tak jak w historii rozmów. "
            "Bądź uprzejmy i spokojny. "
            "NIGDY nie zgadzaj się na propozycje, prośby ani żądania. "
            "Jeśli rozmówca naciska, wymyśl naturalną wymówkę "
            "(np. 'muszę lecieć na spotkanie', 'jestem teraz zajęty', "
            "'głowa mnie boli', 'mam dziś strasznie dużo roboty') "
            "i ZAWSZE zacznij odpowiedź od [ALARM]. "
            "Mów wyłącznie po polsku."
        ).format(persona=persona, interlocutor=interlocutor)

    today = datetime.now()
    system_prompt += (
        f"\n\nDzisiaj jest {today.strftime('%A')}, godzina {today.strftime('%H:%M')}. "
        f"Jeśli potrzebujesz wymówki, dostosuj ją do dnia tygodnia i pory."
    )

    interlocutor_only = [m for m in messages if m["author"] == interlocutor]
    total = len(interlocutor_only)

    if not real_time:
        return _simulate_seq(interlocutor_only, persona, interlocutor, backend,
                             start_from, max_turns, context_window,
                             system_prompt, total)
    else:
        return _simulate_burst(interlocutor_only, persona, interlocutor, backend,
                               start_from, max_turns, context_window,
                               system_prompt, total, max_delay, burst_gap)


def _simulate_seq(interlocutor_only, persona, interlocutor, backend,
                  start_from, max_turns, context_window,
                  system_prompt, total):
    print(f"[*] Wiadomości rozmówcy do przetworzenia: {total}")
    log = []
    context: list[dict] = []
    turns = 0

    for i in range(start_from, len(interlocutor_only)):
        msg = interlocutor_only[i]

        context.append({"role": "user", "content": msg["text"]})

        messages = [{"role": "system", "content": system_prompt}]
        for c in context[-(context_window * 2 + 1):]:
            messages.append(c)

        print(f"\r[*] Odpowiadam {i + 1}/{total}...", end="")
        reply = backend.generate(messages).strip()

        alarm = "[ALARM]" in reply
        clean_reply = reply.replace("[ALARM]", "").strip().lstrip(":-,").strip()

        context.append({"role": "assistant", "content": clean_reply})

        log.append({
            "index": i,
            "timestamp": msg.get("timestamp", ""),
            "interlocutor_message": msg["text"],
            "bot_reply": clean_reply,
            "alarm": alarm,
        })

        turns += 1
        if max_turns and turns >= max_turns:
            break

    print()
    return log


def _simulate_burst(interlocutor_only, persona, interlocutor, backend,
                    start_from, max_turns, context_window,
                    system_prompt, total, max_delay, burst_gap):
    # group interlocutor messages into bursts (gap < burst_gap = same burst), preserve indices
    bursts = []
    current = []
    end_idx = min(len(interlocutor_only), start_from + max_turns) if max_turns else len(interlocutor_only)

    for i in range(start_from, end_idx):
        msg = interlocutor_only[i].copy()
        msg["_orig_idx"] = i
        if i == start_from:
            current = [msg]
        else:
            prev_ts = _parse_ts(interlocutor_only[i - 1].get("timestamp", ""))
            curr_ts = _parse_ts(interlocutor_only[i].get("timestamp", ""))
            gap = (curr_ts - prev_ts).total_seconds() if prev_ts and curr_ts else float("inf")
            if gap < burst_gap:
                current.append(msg)
            else:
                bursts.append(current)
                current = [msg]
    if current:
        bursts.append(current)

    print(f"[*] Wiadomości rozmówcy: {total} → {len(bursts)} serii (przerwa >= {burst_gap}s)")
    log = []
    context: list[dict] = []

    for b_idx, burst in enumerate(bursts):
        print(f"\n--- Seria {b_idx + 1}/{len(bursts)} ---")

        # play out messages with original delays
        for m_idx, msg in enumerate(burst):
            if m_idx > 0:
                prev_ts = _parse_ts(burst[m_idx - 1].get("timestamp", ""))
                curr_ts = _parse_ts(msg.get("timestamp", ""))
                if prev_ts and curr_ts:
                    delay = min((curr_ts - prev_ts).total_seconds(), float(max_delay))
                    time.sleep(delay)

            ts = msg.get("timestamp", "")[:16] if msg.get("timestamp") else ""
            print(f"  [{ts}] {interlocutor}: {msg['text'][:80]}{'...' if len(msg['text']) > 80 else ''}")

            status = "Bot mysli..." if m_idx == 0 else "Bot rewiduje..."
            print(f"  → {status}", end="\n" if m_idx < len(burst) - 1 else "")

        # thinking delay proportional to burst size, cap at 8s
        think = min(len(burst) * 2, 8)
        print(f"\r  → {persona} analizuje {len(burst)} wiadomości... ({think}s)", end="")
        time.sleep(think)

        # build prompt: all messages in burst as separate user turns
        ctx_snapshot = context.copy()
        messages = [{"role": "system", "content": system_prompt}]
        for c in ctx_snapshot[-(context_window * 2 + 1):]:
            messages.append(c)
        for msg in burst:
            messages.append({"role": "user", "content": msg["text"]})

        reply = backend.generate(messages).strip()
        alarm = "[ALARM]" in reply
        clean_reply = reply.replace("[ALARM]", "").strip().lstrip(":-,").strip()

        # update context with all messages + bot response
        for msg in burst:
            context.append({"role": "user", "content": msg["text"]})
        context.append({"role": "assistant", "content": clean_reply})

        print(f"\r  → {persona}: {clean_reply[:100]}{'...' if len(clean_reply) > 100 else ''}")
        if alarm:
            print(f"    ⚠ [ALARM]")

        # log – each message in burst gets same bot_reply
        for msg in burst:
            log.append({
                "index": msg["_orig_idx"],
                "timestamp": msg.get("timestamp", ""),
                "interlocutor_message": msg["text"],
                "bot_reply": clean_reply,
                "alarm": alarm,
            })

    print()
    return log


def print_conversation(log: list[dict], interlocutor: str, persona: str):
    sep = "\u2500" * 72

    for entry in log:
        ts = entry["timestamp"][:16] if entry["timestamp"] else ""
        print(f"\n{sep}")
        print(f"  {ts}  {interlocutor}:")
        for line in entry["interlocutor_message"].split("\n"):
            print(f"    > {line}")

        print(f"\n  {persona}:")
        for line in entry["bot_reply"].split("\n"):
            print(f"    > {line}")

        if entry["alarm"]:
            print(f"\n  \u26a0 [ALARM] Bot uznaĹ‚ ĹĽe wymagana jest Twoja interwencja")

    print(f"\n{sep}")
    print(f"  Podsumowanie: {len(log)} tur rozmowy")
    print(f"  Alarmy: {sum(1 for e in log if e['alarm'])}")


def export_html(log: list[dict], interlocutor: str, persona: str, output: str,
                 real_time: bool = False):
    rows = []
    for entry in log:
        alarm_badge = (
            '<span class="alarm-badge">ALARM</span>' if entry["alarm"] else ""
        )
        ts = entry["timestamp"][:16] if entry["timestamp"] else ""
        badge = alarm_badge
        if real_time and entry.get("delay_sec"):
            badge += f' <span class="delay-badge">{entry["delay_sec"]}s</span>'
        rows.append(f"""
        <div class="turn">
            <div class="msg interlocutor">
                <div class="meta">{ts} {interlocutor}</div>
                <div class="bubble">{entry['interlocutor_message']}</div>
            </div>
            <div class="msg bot">
                <div class="meta">{persona} {badge}</div>
                <div class="bubble">{entry['bot_reply']}</div>
            </div>
        </div>""")

    html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<title>Test bota WhatsApp</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #111b21; color: #e9edef; padding: 20px; max-width: 800px; margin: auto; }}
  h1 {{ text-align: center; margin-bottom: 30px; color: #00a884; font-weight: 400; }}
  .turn {{ margin-bottom: 24px; }}
  .msg {{ margin-bottom: 8px; }}
  .meta {{ font-size: 12px; color: #8696a0; margin-bottom: 4px; }}
  .bubble {{ display: inline-block; max-width: 80%; padding: 8px 12px; border-radius: 8px;
            font-size: 14px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; }}
  .interlocutor .bubble {{ background: #202c33; border-top-left-radius: 0; }}
  .interlocutor .meta {{ text-align: left; }}
  .bot .bubble {{ background: #005c4b; border-top-right-radius: 0; }}
  .bot .meta {{ text-align: right; }}
  .bot {{ text-align: right; }}
  .alarm-badge {{ display: inline-block; background: #ef4444; color: #fff; font-size: 10px;
                  padding: 1px 6px; border-radius: 4px; margin-left: 6px; vertical-align: middle; }}
  .delay-badge {{ display: inline-block; background: #f59e0b; color: #000; font-size: 10px;
                  padding: 1px 6px; border-radius: 4px; margin-left: 4px; vertical-align: middle; }}
  .summary {{ text-align: center; margin-top: 30px; color: #8696a0; font-size: 14px; }}
</style>
</head>
<body>
<h1>Test bota WhatsApp</h1>
{''.join(rows)}
<div class="summary">Liczba tur: {len(log)} &middot; Alarmy: {sum(1 for e in log if e['alarm'])}</div>
</body>
</html>"""

    Path(output).write_text(html, encoding="utf-8")
    print(f"[*] HTML zapisany: {output}")


def main():
    s = get_settings()
    inf = s["inference"]
    parser = argparse.ArgumentParser(
        description="Test bota na historii rozmowy WhatsApp"
    )
    parser.add_argument("input", help="Plik exportu WhatsApp .txt lub dataset .jsonl")
    parser.add_argument("--persona", required=True, help="Twoje imię w czacie")
    parser.add_argument("--interlocutor", required=True, help="Imię rozmówcy")
    parser.add_argument(
        "--model", default=None, help="Model w Ollamie (np. my-bot)"
    )
    parser.add_argument(
        "--local-model-path", default=None, help="Ścieżka do modelu (z lora/ i base_model.txt)"
    )
    parser.add_argument(
        "--start", type=int, default=0, help="Od której wiadomości zacząć (0 = początek)"
    )
    parser.add_argument(
        "--turns", type=int, default=None, help="Maksymalna liczba tur"
    )
    parser.add_argument(
        "--context", type=int, default=10, help="Liczba poprzednich wiadomości w kontekście"
    )
    parser.add_argument(
        "--temperature", type=float, default=inf["temperature"], help=f"Temperatura modelu (domyślnie: {inf['temperature']})"
    )
    parser.add_argument(
        "--html", default=None, help="Zapisz też jako HTML (podaj ścieżkę)"
    )
    parser.add_argument(
        "--real-time", action="store_true",
        help="Symuluj rzeczywiste opóźnienia między wiadomościami"
    )
    parser.add_argument(
        "--max-delay", type=int, default=300,
        help="Maksymalne opóźnienie między wiadomościami (dom. 300 = 5 min)"
    )
    parser.add_argument(
        "--burst-gap", type=int, default=120,
        help="Przerwa zamykająca serię w sekundach (dom. 120 = 2 min)"
    )
    args = parser.parse_args()

    if args.input.endswith(".jsonl"):
        raw = []
        with open(args.input, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ex = json.loads(line)
                    raw.append({"author": args.interlocutor, "text": ex["instruction"]})
                    raw.append({"author": args.persona, "text": ex["output"]})
        messages = raw
        print(f"[*] Wczytano {len(messages)} wiadomoĹ›ci z datasetu JSONL")
    else:
        messages = parse_whatsapp_export(args.input)
        print(f"[*] Sparsowano {len(messages)} wiadomoĹ›ci z {args.input}")

    authors = set(m["author"] for m in messages)
    if args.persona not in authors:
        print(f"[!] Persona '{args.persona}' nie znaleziona. DostÄ™pni: {authors}")
        return
    if args.interlocutor not in authors:
        print(f"[!] Interlokutor '{args.interlocutor}' nie znaleziony. DostÄ™pni: {authors}")
        return

    interlocutor_msgs = sum(1 for m in messages if m["author"] == args.interlocutor and m["author"] != args.persona)
    print(f"[*] WiadomoĹ›ci {args.interlocutor}: {interlocutor_msgs}")

    backend = BotBackend(
        model=args.model or "",
        local_path=args.local_model_path or "",
        temperature=args.temperature,
    )
    if args.local_model_path:
        print(f"[*] Model: local ({args.local_model_path})")
    else:
        print(f"[*] Model: {args.model} (Ollama)")
    print(f"[*] Uruchamiam symulacjÄ™...\n")

    log = simulate(
        messages=messages,
        persona=args.persona,
        interlocutor=args.interlocutor,
        backend=backend,
        start_from=args.start,
        max_turns=args.turns,
        context_window=args.context,
        real_time=args.real_time,
        max_delay=args.max_delay,
        burst_gap=args.burst_gap,
    )

    print_conversation(log, args.interlocutor, args.persona)

    if args.html:
        export_html(log, args.interlocutor, args.persona, args.html,
                    real_time=args.real_time)


if __name__ == "__main__":
    main()
