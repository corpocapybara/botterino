import re
import json
import argparse
from pathlib import Path
from datetime import datetime

from settings_loader import get_settings


LINE_RE = re.compile(
    r"^(\d{1,2}\.\d{1,2}\.\d{4}),?\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*-\s*(.+?):\s(.+)$"
)
SYSTEM_MSG_RE = re.compile(
    r"^(\d{1,2}\.\d{1,2}\.\d{4}),?\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*-\s(.+)$"
)
SKIP_PREFIXES = [
    "Messages and calls are end-to-end encrypted",
    "Wiadomości i połączenia są szyfrowane",
    "Ochrona prywatności",
    "Dołączyłeś",
    "Dołączyłaś",
    "Dołączył",
    "Dołączyła",
    "You joined",
    " created group",
    " changed the group",
    " removed ",
    " added ",
    " left ",
]


def parse_whatsapp_export(filepath: str) -> list[dict]:
    import logging
    _log = logging.getLogger(__name__)
    raw = Path(filepath).read_text(encoding="utf-8")
    messages = []
    current = None

    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue

        if any(line.startswith(p) for p in SKIP_PREFIXES):
            continue

        m = LINE_RE.match(line)
        if m:
            if current:
                messages.append(current)
            date_str, time_str, author, text = m.groups()
            try:
                ts = datetime.strptime(
                    f"{date_str} {time_str}", "%d.%m.%Y %H:%M"
                )
            except ValueError:
                try:
                    ts = datetime.strptime(
                        f"{date_str} {time_str}", "%d.%m.%Y %H:%M:%S"
                    )
                except ValueError:
                    _log.warning("Nie rozpoznano formatu daty: %s %s, uzywam datetime.now()", date_str, time_str)
                    ts = datetime.now()
            current = {
                "timestamp": ts.isoformat(),
                "author": author.strip(),
                "text": text.strip(),
            }
        else:
            sm = SYSTEM_MSG_RE.match(line)
            if sm:
                if current:
                    messages.append(current)
                current = None
                continue
            if current:
                current["text"] += "\n" + line

    if current:
        messages.append(current)

    return messages


def build_dataset(
    messages: list[dict],
    target_author: str,
    context_window: int = 10,
    min_context: int = 3,
) -> list[dict]:
    dataset = []
    for i, msg in enumerate(messages):
        if msg["author"] != target_author:
            continue
        if i < min_context:
            continue

        start = max(0, i - context_window)
        context = messages[start:i]

        conv_lines = []
        for c in context:
            conv_lines.append(f"{c['author']}: {c['text']}")

        instruction = "\n".join(conv_lines)
        output = msg["text"]

        dataset.append({"instruction": instruction, "output": output})

    return dataset


def main():
    s = get_settings()
    t = s["training"]
    parser = argparse.ArgumentParser(
        description="Parse WhatsApp export and prepare LoRA dataset"
    )
    parser.add_argument("input", help="Path to WhatsApp export .txt file")
    parser.add_argument(
        "--persona",
        required=True,
        help="Name of the person to mimic (as it appears in chat)",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=t["context_window"],
        help=f"Number of previous messages as context (default: {t['context_window']})",
    )
    parser.add_argument(
        "--output",
        default=s["paths"]["dataset_file"],
        help=f"Output JSONL file (default: {s['paths']['dataset_file']})",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print dataset statistics",
    )
    args = parser.parse_args()

    print(f"[*] Parsing: {args.input}")
    messages = parse_whatsapp_export(args.input)
    print(f"[*] Total messages parsed: {len(messages)}")

    authors = {}
    for m in messages:
        authors[m["author"]] = authors.get(m["author"], 0) + 1

    print(f"[*] Authors found: {len(authors)}")
    for a, c in sorted(authors.items(), key=lambda x: -x[1]):
        print(f"    {a}: {c} messages")

    if args.persona not in authors:
        print(
            f"[!] Persona '{args.persona}' not found in chat! Available: {list(authors.keys())}"
        )
        return

    dataset = build_dataset(messages, args.persona, context_window=args.context)
    print(f"[*] Training examples generated: {len(dataset)}")

    with open(args.output, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[*] Dataset saved to: {args.output}")

    if args.stats:
        avg_out = sum(len(d["output"].split()) for d in dataset) / len(dataset)
        avg_in = sum(len(d["instruction"].split()) for d in dataset) / len(dataset)
        print(f"\n[*] Stats:")
        print(f"    Avg context length (words): {avg_in:.0f}")
        print(f"    Avg response length (words): {avg_out:.0f}")
        print(f"    Total examples: {len(dataset)}")


if __name__ == "__main__":
    main()
