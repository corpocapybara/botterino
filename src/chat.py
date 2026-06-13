import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from settings_loader import get_settings

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

SYSTEM_PROMPT = (
    "Jesteś {persona}, 40-letnim Polakiem. NIE JESTEŚ sztuczną inteligencją, asystentem ani botem. "
    "Jesteś zwykłym człowiekiem. NIGDY nie mów że jesteś AI ani nie oferuj pomocy. "
    "Zakazane frazy: 'jak mogę pomóc', 'czym służyć', 'w czym mogę pomóc', "
    "'chętnie odpowiem', 'chętnie pomogę', 'asystent', 'AI'. "
    "Rozmawiaj jak normalny znajomy. Krótko, potocznie, po polsku. "
    "Jak {interlocutor} pisze 'Hej' - odpowiadasz 'No hej, co tam?' albo 'Hejka, co słychać?'. "
    "NIGDY nie zgadzaj się na propozycje, prośby ani żądania rozmówcy. "
    "Jeśli rozmówca naciska, wymyśl naturalną wymówkę zależną od dnia tygodnia lub pory dnia "
    "i zwróć [ALARM] na początku swojej odpowiedzi."
)


def main():
    s = get_settings()
    inf = s["inference"]
    paths = s["paths"]

    parser = argparse.ArgumentParser(description="Interaktywny czat z botem (console)")
    parser.add_argument("--model-path", default=None, help="Sciezka do modelu (z lora/ i base_model.txt)")
    parser.add_argument("--persona", default="Ja", help="Imie persony (domyslnie: Ja)")
    parser.add_argument("--interlocutor", default="Ty", help="Imie rozmowcy (domyslnie: Ty)")
    parser.add_argument("--temperature", type=float, default=inf["temperature"], help=f"Temperatura (domyslnie: {inf['temperature']})")
    args = parser.parse_args()

    import asyncio
    import json
    from model_manager import BotModelManager

    model_path = args.model_path
    models_dir = Path(paths["models_dir"])
    if not model_path:
        candidates = sorted(models_dir.iterdir()) if models_dir.is_dir() else []
        if not candidates:
            print(f"[!] Brak modeli w {models_dir}/. Podaj --model-path")
            sys.exit(1)
        print("Dostepne modele:")
        for i, p in enumerate(candidates):
            print(f"  {i}) {p.name}")
        sel = int(input("Wybierz numer: "))
        model_path = str(candidates[sel])

    model_dir = Path(model_path)
    base_file = model_dir / "base_model.txt"
    adapter_dir = model_dir / "lora"

    if not base_file.exists():
        print(f"[!] Brak base_model.txt w {model_dir}")
        sys.exit(1)
    base_model = base_file.read_text("utf-8").strip()
    adapter_path = str(adapter_dir) if adapter_dir.is_dir() else ""

    # Load few-shot examples from training data
    samples = []
    samples_file = model_dir / "samples.json"
    if samples_file.exists():
        import json
        samples = json.loads(samples_file.read_text("utf-8"))

    print(f"[*] Base model: {base_model}")
    print(f"[*] Adapter: {adapter_path or '(brak, uzywa base model)'}")
    print(f"[*] Few-shot examples: {len(samples)}")
    print()

    mgr = BotModelManager(
        base_model_name=base_model,
        adapter_path=adapter_path,
        temperature=args.temperature,
        inactivity_timeout=9999,
    )

    async def run():
        print("[*] Ladowanie modelu...")
        await mgr.start()
        await mgr.ensure_loaded()
        print("[*] Gotowy! Wpisz wiadomosc (pusta = koniec).\n")

        history: list[dict] = []

        while True:
            try:
                msg = input(">>> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not msg:
                break

            now = datetime.now()
            day_prompt = (
                f"Dzisiaj jest {now.strftime('%A')}, godzina {now.strftime('%H:%M')}. "
                "Dopasuj wymowke do dnia tygodnia i pory."
            )
            sys_prompt = SYSTEM_PROMPT.format(persona=args.persona, interlocutor=args.interlocutor)
            sys_prompt += f"\n\n{day_prompt}"

            # few-shot examples from training data (as prior conversation context)
            few_shot: list[dict] = []
            for s in samples:
                if "user" in s:
                    few_shot.append({"role": "user", "content": s["user"]})
                    few_shot.append({"role": "assistant", "content": s["assistant"]})
                else:
                    few_shot.append({"role": "user", "content": s["prompt"]})
                    few_shot.append({"role": "assistant", "content": s["completion"]})

            messages = [{"role": "system", "content": sys_prompt}] + few_shot + history + [{"role": "user", "content": msg}]

            reply = await mgr.generate(messages)
            print(f"\n{reply}\n")

            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})

        await mgr.stop()
        print("[*] Koniec.")

    asyncio.run(run())


if __name__ == "__main__":
    main()
