# whatapp-bot

WhatsApp bot z lokalnym LLM, fine-tuning LoRA i alarmami (ntfy.sh / Windows Toast). 
Modele nadają nazwy jak `Ja-z-Ktos` i są w pełni zarządzane przez skrypty PowerShell.

## Szybki start

```powershell
.\install.ps1                              # zależności (pip, npm)
# wrzuć export WhatsApp do exports/chat.txt
.\train.ps1                                # wytrenuj model
.\test-bot.ps1                             # przetestuj zanim wdrożysz
.\start-bot.ps1                            # uruchom na żywo
```

## Skrypty

### `install.ps1`

Sprawdza Python/Node.js/Ollama, instaluje pip i npm, tworzy `exports/` `models/` `reports/` i domyślny `config.json`.

```powershell
.\install.ps1
```

### `train.ps1`

1. Szuka `.txt` w `exports/` (lub w katalogu głównym) – albo pytasz o ścieżkę
2. Parsuje czat i pokazuje listę autorów
3. Pytasz: **kogo ma udawać** → **z kim rozmawia**
4. Automatycznie nazywa model `{Persona}-z-{Interlocutor}`
5. Pytasz: **model bazowy** (Mistral-Nemo 12B lub Qwen 2.5 7B)
6. Uruchamia fine-tuning LoRA → zapisuje do `models/{nazwa}/`
7. Rejestruje model w Ollamie

```powershell
.\train.ps1                                              # interaktywnie
.\train.ps1 -ChatFile chat.txt -Persona "Ja" -Interlocutor "Ktos"  # bez pytań
```

### `test-bot.ps1`

Testuje model na historii: podaje wiadomości rozmówcy po kolei, 
bot odpowiada. Generuje HTML w stylu WhatsApp i otwiera w przeglądarce.

```powershell
.\test-bot.ps1                                    # interaktywnie
.\test-bot.ps1 -ChatFile chat.txt -Model "Ja-z-Ktos" -Turns 20
```

### `start-bot.ps1`

Uruchamia serwer + WhatsApp bridge:

1. Pokazuje listę wytrenowanych modeli (z `ollama list`)
2. Pyta o kontakt rozmówcy
3. Pyta o ntfy.sh topic
4. Uruchamia `server.py` w tle
5. Uruchamia `bridge.js` – skanujesz QR telefonem → bot żyje

```powershell
.\start-bot.ps1                        # interaktywnie
.\start-bot.ps1 -Model "Ja-z-Ktos" -Contact "Imię"  # bez pytań
```

## Struktura

```
whatapp-bot/
├── install.ps1          # instalacja zależności
├── train.ps1            # trenowanie modelu (interaktywny)
├── test-bot.ps1         # testowanie modelu + HTML
├── start-bot.ps1        # uruchomienie na żywo
├── parse_chat.py        # parsowanie exportu → dataset JSONL
├── train_lora.py        # LoRA fine-tuning unsloth → GGUF
├── test_bot.py          # symulacja odpowiedzi + export HTML
├── server.py            # FastAPI: Ollama + alarmy + raporty
├── bridge.js            # whatsapp-web.js bridge + interwencja
├── config.json          # konfiguracja
├── .gitignore
├── requirements.txt     # python
├── package.json         # node
├── exports/             # ← wrzucaj tu exporty WhatsApp (.txt)
├── models/              # ← wytrenowane modele (GGUF + Modelfile)
└── reports/             # raporty konwersacji (.txt)
```

## Automatyczna zwłoka

Gdy bot nie może odpowiedzieć (alarm), wysyła pierwsze zdanie zwłoki (wygenerowane przez LLM), 
a potem co ~30s kolejne – dopasowane do dnia tygodnia, pory i kontekstu rozmowy.

Dzięki temu rozmówca nie czeka w ciszy, a Ty masz czas zareagować.

## Tryb interwencji (human-in-the-loop)

Gdy bot uzna że nie może sam odpowiedzieć (alarm), przechodzi w **tryb interwencji**:

```
--- INTERWENCJA: 48-1234567890@c.us ---
  ANALIZA: Rozmówca naciska o zgodę na zwrot pieniędzy, 
           wyraźnie poirytowany. Bot odmówił zgodnie z instrukcją.
  Rozmówca: Żądam rozmowy z przełożonym!
  Bot: Przykro mi, nie mogę podjąć takiej decyzji.
  (wpisz odpowiedź, /bot=auto, /skip=ignoruj, /list=konwersacje)
  > _
```

Po wpisaniu odpowiedzi → trafia na WhatsApp jako wiadomość od Ciebie. Po wysłaniu możesz:
- `/bot` – wrócić do trybu automatycznego
- Enter – dalej pisać jako człowiek

Komendy w konsoli:

| Komenda | Działa na | Efekt |
|---------|-----------|-------|
| `/bot` | obecną konwersację | przełącza w tryb AUTO |
| `/human` | obecną konwersację | przełącza w tryb RĘCZNY |
| `/list` | wszystkie | lista konwersacji i ich trybów |
| `/skip` | obecną | pomija, czeka na kolejną wiadomość |

## Raporty konwersacji

Bot automatycznie generuje raporty podsumowujące po:

1. **Bezczynności** – 15 minut od ostatniej wiadomości (konfigurowalne w `config.json` → `inactivity_timeout_minutes`)
2. **Zamknięciu bridge'a** – Ctrl+C na `bridge.js` wysyła żądanie raportów
3. **Zamknięciu serwera** – `server.py` generuje raporty dla wszystkich aktywnych konwersacji

Raport zawiera:
- Podsumowanie rozmowy
- Nastrój rozmówcy (zdenerwowany, spokojny, naciskający itp.)
- Czy rozmówca czegoś żądał / nalegał
- Jak bot sobie poradził
- Czy właściciel powinien osobiście odpisać

Raporty trafiają do:
- `reports/` jako pliki `.txt`
- `ntfy.sh` push na telefon
- Windows Toast na pulpicie

## Architektura

```
WhatsApp ←→ bridge.js (Node) ←HTTP→ server.py (FastAPI) ←HTTP→ Ollama
                                                ↓
                                        ntfy.sh + Windows Toast
                                                ↓
                                          reports/*.txt
```
