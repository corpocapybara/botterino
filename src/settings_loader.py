import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SETTINGS_PATH = _ROOT / "settings.json"
_CONFIG_PATH = _ROOT / "config.json"


def load_settings() -> dict:
    """Load settings.json with defaults."""
    defaults = {
        "general": {
            "server_url": "http://localhost:8000",
            "inactivity_timeout_minutes": 15,
        },
        "paths": {
            "exports_dir": str(_ROOT / "exports"),
            "models_dir": str(_ROOT / "models"),
            "reports_dir": str(_ROOT / "reports"),
            "dataset_file": str(_ROOT / "dataset.jsonl"),
            "lora_checkpoints_dir": str(_ROOT / "lora-checkpoints"),
        },
        "training": {
            "base_model": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
            "alternative_base_model": "unsloth/mistral-nemo-instruct-2407-bnb-4bit",
            "epochs": 3,
            "learning_rate": 0.0002,
            "rank": 8,
            "batch_size": 2,
            "gradient_accumulation_steps": 4,
            "warmup_steps": 10,
            "eval_steps": 50,
            "eval_split": 0.05,
            "context_window": 8,
            "min_context": 3,
            "response_template": "<|im_start|>assistant\n",
            "lora_dropout": 0,
            "use_rslora": False,
            "optimizer": "adamw_8bit",
            "seed": 42,
        },
        "inference": {
            "temperature": 0.7,
            "max_new_tokens": 64,
            "max_seq_length": 1024,
            "top_p": 0.9,
            "use_unsloth": False,
            "attn_implementation": "sdpa",
            "load_in_4bit": True,
            "inactivity_timeout_minutes": 15,
            "track_timing": False,
        },
        "whatsapp": {
            "target_contact": "",
            "persona_name": "",
            "history_size": 20,
            "cache_size": 100,
        },
        "alerts": {
            "ntfy_topic": "",
        },
    }
    if _SETTINGS_PATH.exists():
        try:
            user = json.loads(_SETTINGS_PATH.read_text("utf-8"))
            for section, values in user.items():
                if isinstance(values, dict) and section in defaults:
                    defaults[section].update(values)
                else:
                    defaults[section] = values
        except (json.JSONDecodeError, OSError):
            pass
    return defaults


def load_config() -> dict:
    """Load config.json with defaults (runtime settings for bridge.js + server.py)."""
    defaults = {
        "ollama_url": "http://localhost:11434/api/chat",
        "ollama_model": "",
        "model_path": "",
        "temperature": 0.7,
        "max_new_tokens": 64,
        "max_seq_length": 1024,
        "target_contact": "",
        "persona_name": "",
        "ntfy_topic": "",
        "server_url": "http://localhost:8000",
        "history_size": 20,
        "cache_size": 100,
        "inactivity_timeout_minutes": 15,
    }
    if _CONFIG_PATH.exists():
        try:
            user = json.loads(_CONFIG_PATH.read_text("utf-8"))
            for key, value in user.items():
                if isinstance(value, str) and value.startswith("_"):
                    continue
                defaults[key] = value
        except (json.JSONDecodeError, OSError):
            pass
    return defaults


# Cache for performance
_SETTINGS_CACHE: dict | None = None
_CONFIG_CACHE: dict | None = None


def get_settings(force: bool = False) -> dict:
    global _SETTINGS_CACHE
    if _SETTINGS_CACHE is None or force:
        _SETTINGS_CACHE = load_settings()
    return _SETTINGS_CACHE


def get_config(force: bool = False) -> dict:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None or force:
        _CONFIG_CACHE = load_config()
    return _CONFIG_CACHE
