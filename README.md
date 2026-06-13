# botterino

WhatsApp bot z lokalnym LLM (HF Transformers + LoRA), alarmami (ntfy.sh / Windows Toast)
i raportami konwersacji.

## Szybki start

```powershell
.\install.ps1                              # zależności (pip, npm) + tworzy config.json i settings.json (obecnie tylko lokalnie, poza repo)
# wrzuć export WhatsApp do exports/chat.txt
.\train.ps1                                # wytrenuj model (ustawienia w settings.json)
.\test-bot.ps1                             # przetestuj zanim wdrożysz
.\start-bot.ps1                            # uruchom na żywo (server.py + bridge.js)
```

## Konfiguracja — `settings.json` vs `config.json`

Dwa pliki, różne role:

| Plik | Rola | Kiedy edytować |
|------|------|----------------|
| **`settings.json`** | Stałe domyślne projektu (epoki treningu, model bazowy, temperatura inferencji, ścieżki) | Przy zmianie sprzętu, modelu lub domyślnych parametrów |
| **`config.json`** | Nadpisania uruchomieniowe (kontakt WhatsApp, ntfy topic, `model_path`) | `start-bot.ps1` aktualizuje go automatycznie; edytuj ręcznie gdy zmieniasz cel WhatsApp |

**Zasada**: `config.json` nadpisuje `settings.json` gdy ten sam klucz istnieje w obu. `settings.json` to trwałe ustawienia projektu; `config.json` to tymczasowe nadpisania na potrzeby konkretnego uruchomienia.

### `settings.json` — kluczowe sekcje

| Sekcja | Klucze |
|--------|--------|
| `training` | `base_model`, `epochs`, `learning_rate`, `rank`, `batch_size` |
| `inference` | `temperature`, `max_new_tokens`, `use_unsloth`, `top_p` |
| `whatsapp` | `history_size`, `cache_size` |
| `paths` | `exports_dir`, `models_dir`, `reports_dir` |

## Skrypty

### `install.ps1`
Instaluje Python/Node.js zależności, tworzy katalogi (`exports/`, `models/`, `reports/`),
domyślny `config.json` i `settings.json`.

### `train.ps1`
1. Szuka `.txt` w `exports/`
2. Parsuje czat i pokazuje autorów
3. Pyta: kogo ma udawać → z kim rozmawia
4. Nazywa model `{Persona}-z-{Interlocutor}`
5. Pyta: model bazowy (domyślnie Qwen2.5-7B-Instruct)
6. Uruchamia LoRA fine-tuning → `models/{nazwa}/lora/`
7. Próbuje skonwertować do GGUF (jeśli cmake dostępny)

```powershell
.\train.ps1 -ChatFile chat.txt -Persona "Ja" -Interlocutor "Ktos"
```

### `test-bot.ps1`
Testuje model na historii: podaje wiadomości rozmówcy po kolei, bot odpowiada.
Generuje HTML w stylu WhatsApp i otwiera w przeglądarce.

```powershell
.\test-bot.ps1 -ChatFile chat.txt -Model "Ja-z-Ktos" -Turns 20
```

Flag `-Realtime` symuluje oryginalne opóźnienia między wiadomościami.

### `start-bot.ps1`
Uruchamia serwer LLM + WhatsApp bridge:
1. Pokazuje wytrenowane modele lokalne (z `models/`)
2. Pyta o kontakt rozmówcy
3. Pyta o ntfy.sh topic
4. Uruchamia `server.py` w tle
5. Uruchamia `bridge.js` — skanujesz QR → bot żyje

## Architektura

```
WhatsApp ←→ bridge.js (Node, whatsapp-web.js) ←HTTP→ server.py (FastAPI) ←→ model_manager.py (HF Transformers + LoRA)
                                                                      ↓
                                                              ntfy.sh + Windows Toast + reports/*.txt
```

Dwie ścieżki inferencji:
- **SDPA** (domyślnie) — ~7.2 T/s, ~8s ładowanie. Używa `AutoModelForCausalLM` z `attn_implementation="sdpa"`.
- **Unsloth** (`use_unsloth: true` w `settings.json`) — ~3.6 T/s, ~43s ładowanie. Wymagane dla modeli base.

## Struktura projektu

```
botterino/
├── src/                   # ← cały kod Python
│   ├── settings_loader.py współdzielony moduł ładowania konfiguracji
│   ├── model_manager.py   BotModelManager — dwie ścieżki inferencji
│   ├── server.py          FastAPI: /chat, /stall, /report, /health
│   ├── train_lora.py      LoRA fine-tuning (unsloth)
│   ├── parse_chat.py      parsowanie exportu WhatsApp → dataset JSONL
│   ├── chat.py            interaktywny czat konsolowy
│   └── test_bot.py        symulacja odpowiedzi + export HTML
├── bridge.js              WhatsApp bridge (Node)
├── install.ps1 ★          instalacja zależności
├── train.ps1 ★            trenowanie modelu (interaktywny)
├── test-bot.ps1 ★         testowanie modelu
├── start-bot.ps1 ★        uruchomienie na żywo
├── exports/               ← exporty WhatsApp (.txt)
├── models/                ← wytrenowane modele (LoRA adapter + base_model.txt)
├── reports/               ← raporty konwersacji (.txt)
└── tests/                 testy jednostkowe + sample_chat.txt
```

`settings.json` i `config.json` **nie istnieją w repo** — są w `.gitignore` i tworzone przez `install.ps1`. `settings.json` zawiera domyślne parametry projektu; `config.json` nadpisuje je dla konkretnego uruchomienia.

(★ = entrypoint — wszystkie operacje przez skrypty PowerShell)

## Automatyczna zwłoka (stalling)

Gdy bot nie może odpowiedzieć (alarm), wysyła pierwsze zdanie zwłoki (wygenerowane przez LLM),
a potem co ~30s kolejne — dopasowane do dnia tygodnia, pory i kontekstu rozmowy.

## Tryb interwencji (human-in-the-loop)

Po alarmie bot przechodzi w tryb interwencji. W konsoli bridge.js:

```
--- INTERWENCJA: 48-1234567890@c.us ---
  ANALIZA: Rozmówca naciska o zgodę na zwrot pieniędzy...
  Rozmówca: Żądam rozmowy z przełożonym!
  Bot: Przykro mi, nie mogę podjąć takiej decyzji.
  (wpisz odpowiedź, /bot=auto, /skip=ignoruj, /list=konwersacje)
  > _
```

Komendy: `/bot` (auto), `/human` (ręczny), `/list` (lista), `/skip` (pomiń).

## Raporty konwersacji

Automatyczne generowanie raportów po:
1. **Bezczynności** — `inactivity_timeout_minutes` od ostatniej wiadomości
2. **Zamknięciu bridge'a** — Ctrl+C wysyła żądanie raportów
3. **Zamknięciu serwera** — `server.py` generuje raporty dla wszystkich aktywnych konwersacji

Raporty trafiają do `reports/` jako `.txt`, push na ntfy.sh oraz Windows Toast.

### ntfy.sh (push na telefon)

`ntfy_topic` w `config.json` to unikalny identyfikator kanału powiadomień. Zainstaluj aplikację [ntfy](https://ntfy.sh) na telefonie, zasubskrybuj ten sam temat — gdy bot zaalarmuje, dostaniesz push.

### Timing odpowiedzi

Dodaj `"track_timing": true` w `settings.json → inference` aby włączyć logowanie czasów odpowiedzi:
- **Server**: zapisuje czas generacji LLM i całkowity czas żądania
- **Bridge**: pokazuje czas servera, czas wysyłki WhatsApp i sumaryczny czas od otrzymania wiadomości do wysłania odpowiedzi
