# whatapp-bot — AI Agent Context

## Project Goal
WhatsApp bot with local LLM inference mimicking a specific person's conversation style. The bot never agrees to requests, stalls when pressured, alerts the human owner via ntfy.sh + Windows Toast, and generates conversation reports after inactivity.

## Architecture Summary

```
WhatsApp ←→ bridge.js (Node, whatsapp-web.js) ←HTTP→ server.py (FastAPI) ←→ model_manager.py (HF Transformers SDPA)
                                                                      ↓
                                                              ntfy.sh + Windows Toast + reports/*.txt
```

Two inference paths exist:
- **SDPA** (default) — 7.2 T/s, ~8s cold start. Uses `AutoModelForCausalLM` + `attn_implementation="sdpa"`.
- **Unsloth** (feature flag `use_unsloth: true`) — 3.6 T/s, ~43s cold start. Needed for base (non-instruct) models.

## Project Structure

```
whatapp-bot/
├── src/                    # All Python source code
│   ├── settings_loader.py  Shared config loader (get_settings / get_config)
│   ├── model_manager.py    BotModelManager — two-path model loader
│   ├── server.py           FastAPI server (/chat, /stall, /report, /health)
│   ├── train_lora.py       Unsloth LoRA fine-tuning
│   ├── parse_chat.py       WhatsApp export parser → JSONL dataset
│   ├── chat.py             Interactive console chat for testing
│   └── test_bot.py         Automated sim + HTML export
├── bridge.js               WhatsApp bridge (Node.js, stays at root)
├── settings.json           All configuration defaults
├── config.json             Runtime overrides (WhatsApp contact, ntfy topic)
├── install.ps1             Entrypoint — installs dependencies + creates configs
├── train.ps1               Entrypoint — interactive LoRA training
├── test-bot.ps1            Entrypoint — interactive test + HTML
├── start-bot.ps1           Entrypoint — starts server + bridge
├── tests/                  Unit tests + sample chat
├── exports/                WhatsApp export files (.txt)
├── models/                 Trained LoRA adapters
└── reports/                Conversation reports (.txt)
```

All Python source files live under `src/`. All user-facing commands go through `.ps1` entrypoints at root level.

## Configuration System

### `settings.json` (training & inference defaults)
```json
{
  "_schema_version": 2,
  "general": { "server_url": "http://localhost:8000", "inactivity_timeout_minutes": 15 },
  "paths": { "exports_dir": "exports", "models_dir": "models", "reports_dir": "reports", ... },
  "training": { "base_model": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "epochs": 3, "learning_rate": 0.0002, ... },
  "inference": { "temperature": 0.7, "max_new_tokens": 64, "use_unsloth": false, ... },
  "whatsapp": { "target_contact": "", "persona_name": "", "history_size": 20, "cache_size": 100 },
  "alerts": { "ntfy_topic": "" }
}
```

### `config.json` (runtime overrides)
- `model_path` — path to trained model dir (`base_model.txt` + `lora/`). If empty, falls back to Ollama.
- `ollama_model` / `ollama_url` — fallback when no local model.
- `target_contact` / `persona_name` — WhatsApp contact filtering.
- `ntfy_topic` — push notification topic.
- All other keys override their `settings.json` counterpart at runtime.

### Load order: `settings.json` → `config.json` (config.json wins)

## Dataset Format (JSONL)
Each line: `{"instruction": "Author1: msg\nAuthor2: msg", "output": "response text"}`

## Training Format
- **Direct format**: Last user message (after last `Author:`) → response.
- `response_template`: `"<|im_start|>assistant\n"` (Qwen format).
- Few-shot examples saved as `user`/`assistant` keys in `samples.json`.

## Entrypoints

All user-facing operations go through `.ps1` scripts at the project root:

| Script | Calls |
|--------|-------|
| `install.ps1` | `pip install`, `npm install`, creates `settings.json` + `config.json` |
| `train.ps1` | `python src/parse_chat.py`, `python src/train_lora.py` |
| `test-bot.ps1` | `python src/test_bot.py` |
| `start-bot.ps1` | `python src/server.py` + `node bridge.js` |

`bridge.js` stays at project root (Node.js entrypoint, reads `config.json` from its own directory).
`package.json` `"start"` script runs `node bridge.js` from root.

## Key Behaviors
- **Never agrees** to requests — stalls, gives time-of-day excuses, or alerts owner.
- **[ALARM]** prefix in response triggers intervention mode.
- **Cold start**: `bridge.js` fetches `HISTORY_SIZE` (20) last messages from WhatsApp.
- **Cache**: `CACHE_SIZE` (100) per conversation, `HISTORY_SIZE` (20) for fetch limit.
- **Auto-unload**: Model unloads from GPU after `inactivity_timeout_minutes` (15).

## Inference Performance (RTX 5060 Laptop, 8.55 GB VRAM)
- SDPA: 7.2–9.6 T/s, cold start ~8s, warm ~5-7s per 64-token response.
- Unsloth: 3.6 T/s, cold start ~43s.

## Training Notes
- LoRA adapter is ~77 MB (0.26% of base model parameters).
- Base models: Qwen2.5-7B-Instruct (recommended) or Mistral-Nemo 12B (too large for 8GB VRAM).
- Instruct models are RLHF-trained as AI assistants — hard to override AI persona with LoRA.
- Base (non-instruct) models need many more epochs to learn conversational structure.

## `ntfy_topic`

[ntfy.sh](https://ntfy.sh) is a free push notification service. The bot uses it to send alerts to your phone when intervention is needed. Set `ntfy_topic` to any unique string (e.g. `"moj-bot-123"`), then install the ntfy app on your phone and subscribe to the same topic. When the bot triggers an alarm, you get a push notification.

## `track_timing` (optional)

Set `inference.track_timing: true` in `settings.json` to enable response-time logging. When enabled:
- **Server-side** (`server.py`): logs `[TIMING]` with LLM generation time and total request time per `/chat` call
- **Bridge-side** (`bridge.js`): prints `[TIMING]` lines showing server round-trip time (`server=`), WhatsApp send delay (`reply_to_sent=`), and total from message receipt to sent (`total=`)

Default is `false`. Enable when profiling performance.

## `config.json` vs `settings.json`

| Aspect | `settings.json` | `config.json` |
|--------|----------------|---------------|
| **Purpose** | Permanent defaults (training params, inference settings, paths) | Runtime overrides (WhatsApp contact, ntfy topic, model path) |
| **Created by** | `install.ps1` (once) | `install.ps1` + updated by `start-bot.ps1` on each run |
| **When to edit** | When you change hardware, model, or want different training defaults | When you change WhatsApp target or notification settings |
| **Load order** | Base config | Overrides `settings.json` when same key exists |
| **Key contents** | `training.epochs`, `training.base_model`, `inference.temperature`, `paths.*` | `target_contact`, `ntfy_topic`, `model_path`, `ollama_model` |
| **Commited to git?** | No (`.gitignore`) | No (`.gitignore`) |

**Rule of thumb**: Edit `settings.json` for permanent project-wide defaults. Edit `config.json` for runtime-specific overrides — it's meant to be updated by `start-bot.ps1` on every run. If a key exists in both, `config.json` wins.

## Environment
- OS: Windows, PowerShell 5.1 (UTF-8 BOM required)
- Python 3.14.5, CUDA 13.1, torch nightly 2.13.0.dev+cu132
- `bitsandbytes` forced to cu130 via `BNB_CUDA_VERSION=130`
- sm_120 Blackwell (RTX 5060)
