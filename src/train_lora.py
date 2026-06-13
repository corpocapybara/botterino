import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import json
import argparse
from pathlib import Path

from settings_loader import get_settings

# --- Python 3.14 workaround dla datasets/dill ---
import datasets.fingerprint
import datasets.arrow_dataset
_fake_fp = lambda *a, **kw: "0000000000000000000000000000000000000000"
datasets.fingerprint.generate_fingerprint = _fake_fp
datasets.arrow_dataset.generate_fingerprint = _fake_fp

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTConfig, SFTTrainer
from datasets import Dataset


SYSTEM_PROMPT = (
    "Jesteś {persona}, zwykłym Polakiem. NIE JESTEŚ sztuczną inteligencją, asystentem ani botem. "
    "Jesteś człowiekiem. NIGDY nie mów że jesteś AI ani nie oferuj pomocy. "
    "Zakazane frazy: 'jak mogę pomóc', 'czym służyć', 'w czym mogę pomóc', "
    "'chętnie odpowiem', 'chętnie pomogę', 'asystent', 'AI'. "
    "TO JEST POCZĄTEK ROZMOWY - nie znasz jeszcze rozmówcy ani kontekstu. "
    "Rozmawiaj naturalnie, krótko, po polsku. "
    "NIGDY nie zgadzaj się na propozycje, prośby ani żądania rozmówcy. "
    "Jeśli rozmówca naciska, wymyśl naturalną wymówkę zależną od dnia tygodnia lub pory dnia "
    "i zwróć [ALARM] na początku swojej odpowiedzi."
)


def _last_user_message(instruction: str) -> str:
    lines = instruction.strip().split("\n")
    for line in reversed(lines):
        if ":" in line and not line.startswith("Napisz odpowied"):
            return line.split(":", 1)[1].strip()
    return instruction


def _to_few_shot(instruction: str, output: str) -> dict:
    return {"user": _last_user_message(instruction), "assistant": output}


def main():
    s = get_settings()
    t = s["training"]
    p = s["paths"]

    parser = argparse.ArgumentParser(
        description="LoRA fine-tune model on WhatsApp conversation data"
    )
    parser.add_argument("--dataset", default=p["dataset_file"], help="Path to JSONL dataset file")
    parser.add_argument("--persona", required=True, help="Name of the persona to mimic")
    parser.add_argument("--interlocutor", required=True, help="Name of the other person")
    parser.add_argument("--model", default=t["alternative_base_model"], help="Base HuggingFace model")
    parser.add_argument("--model-name", default=None, help="Model name (default: {persona}-z-{interlocutor})")
    parser.add_argument("--output", default=None, help="Output directory (default: ./models/{model-name})")
    parser.add_argument("--epochs", type=int, default=t["epochs"], help=f"Training epochs (default: {t['epochs']})")
    parser.add_argument("--lr", type=float, default=t["learning_rate"], help=f"Learning rate (default: {t['learning_rate']})")
    parser.add_argument("--rank", type=int, default=t["rank"], help=f"LoRA rank (default: {t['rank']})")
    parser.add_argument("--batch-size", type=int, default=t["batch_size"], help=f"Batch size (default: {t['batch_size']})")
    parser.add_argument("--context-window", type=int, default=t["context_window"], help="Context window (default from settings)")
    parser.add_argument("--response-template", default=t["response_template"], help="Response template for SFT")
    args = parser.parse_args()

    if args.model_name is None:
        args.model_name = f"{args.persona}-z-{args.interlocutor}"
    args.model_name = args.model_name.replace(" ", "-")

    if args.output is None:
        args.output = str(Path(p["models_dir"]) / args.model_name)

    print(f"[*] Model name: {args.model_name}")
    print(f"[*] Loading model: {args.model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=t["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.rank,
        lora_dropout=t["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=t["seed"],
        use_rslora=t["use_rslora"],
        loftq_config=None,
    )

    print(f"[*] Loading dataset: {args.dataset}")
    raw_data = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_data.append(json.loads(line))

    print(f"[*] Total examples: {len(raw_data)}")

    prompts = []
    completions = []
    for ex in raw_data:
        prompts.append(_last_user_message(ex["instruction"]))
        completions.append(ex["output"])

    dataset = Dataset.from_dict({"prompt": prompts, "completion": completions})
    dataset = dataset.train_test_split(test_size=t["eval_split"], seed=t["seed"])
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]

    print(f"[*] Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        max_seq_length=t["max_seq_length"],
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            warmup_steps=t["warmup_steps"],
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim=t["optimizer"],
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=t["eval_steps"],
            save_strategy="no",
            output_dir=p["lora_checkpoints_dir"],
            report_to="none",
            dataset_kwargs={"response_template": args.response_template},
        ),
    )

    print("[*] Starting training...")
    trainer.train()

    # Save LoRA adapter (unmerged, tiny ~80MB) - for fast loading in server.py
    os.makedirs(args.output, exist_ok=True)
    lora_path = os.path.join(args.output, "lora")
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print(f"[*] LoRA adapter saved to: {lora_path}")

    # Save base model reference for server.py / chat.py to know what to load
    with open(os.path.join(args.output, "base_model.txt"), "w", encoding="utf-8") as f:
        f.write(args.model)
    print(f"[*] Base model: {args.model}")

    # Save training metrics
    if trainer.state is not None:
        log_history = trainer.state.log_history
        with open(os.path.join(args.output, "trainer_state.json"), "w", encoding="utf-8") as f:
            json.dump(log_history, f, indent=2)
        print(f"[*] Training metrics: {log_history}")

    # Save few-shot examples from training data (limited to 3 to keep prompt short)
    samples_path = os.path.join(args.output, "samples.json")
    samples = [_to_few_shot(p, c) for p, c in zip(prompts[:3], completions[:3])]
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    print(f"[*] Few-shot examples saved to: {samples_path}")

    # GGUF conversion (optional, needs cmake in PATH + llama.cpp)
    system_msg = SYSTEM_PROMPT.format(
        persona=args.persona, interlocutor=args.interlocutor
    )
    modelfile_path = Path(args.output) / "Modelfile"

    try:
        import shutil
        if shutil.which("cmake") is None:
            for candidate in [
                r"C:\Program Files\CMake\bin",
                r"C:\Program Files (x86)\CMake\bin",
            ]:
                if os.path.isdir(candidate):
                    os.environ["PATH"] = candidate + os.pathsep + os.environ["PATH"]
                    break

        model.save_pretrained_gguf(args.output, tokenizer, quantization_method="q4_k_m")
        modelfile_path.write_text(
            f"FROM ./unsloth.Q4_K_M.gguf\nSYSTEM \"\"\"{system_msg}\"\"\"\n",
            encoding="utf-8",
        )
        print(f"[*] GGUF saved to: {args.output}")
        print(f"[*] Modelfile: {modelfile_path}")
        print()
        print("  Next steps:")
        fpath = str(Path(args.output).resolve())
        print(f"    cd \"{fpath}\"")
        print(f"    ollama create {args.model_name} -f Modelfile")
        print(f'    ollama run {args.model_name} "Cześć, jak się masz?"')
        print()
    except Exception as e:
        print(f"[!] GGUF conversion skipped (install cmake: winget install Kitware.CMake): {e}")
        modelfile_path.write_text(
            f"FROM {args.model}\nSYSTEM \"\"\"{system_msg}\"\"\"\n",
            encoding="utf-8",
        )
        print(f"[*] Modelfile for base model: {modelfile_path}")
        print(f"    (edit FROM to point to your GGUF path after manual conversion)")


if __name__ == "__main__":
    main()
