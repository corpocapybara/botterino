import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import json
import argparse
from pathlib import Path

# --- Python 3.14 workaround dla datasets/dill ---
# Patchemu generate_fingerprint ZANIM transformers/trl zaimportuja datasets
import datasets.fingerprint
import datasets.arrow_dataset
_fake_fp = lambda *a, **kw: "0000000000000000000000000000000000000000"
datasets.fingerprint.generate_fingerprint = _fake_fp
datasets.arrow_dataset.generate_fingerprint = _fake_fp

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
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


def format_example(example: dict, persona: str) -> str:
    return (
        f"Poprzednie wiadomości:\n{example['instruction']}\n\n"
        f"Napisz odpowiedź jako {persona}."
    )


def _make_few_shot(instruction: str, output: str) -> dict:
    lines = instruction.split("\n")
    for line in reversed(lines):
        if ":" in line and not line.startswith("Napisz odpowied"):
            user_msg = line.split(":", 1)[1].strip()
            return {"user": user_msg, "assistant": output}
    return {"user": instruction, "assistant": output}


def main():
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune model on WhatsApp conversation data"
    )
    parser.add_argument(
        "--dataset", required=True, help="Path to JSONL dataset file"
    )
    parser.add_argument(
        "--persona", required=True, help="Name of the persona to mimic"
    )
    parser.add_argument(
        "--interlocutor",
        required=True,
        help="Name of the other person in conversation",
    )
    parser.add_argument(
        "--model",
        default="unsloth/mistral-nemo-instruct-2407-bnb-4bit",
        help="Base model from HuggingFace (default: Mistral-Nemo 12B 4-bit)",
    )
    parser.add_argument(
        "--model-name", default=None,
        help="Ollama model name (default: {persona}-z-{interlocutor})",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output directory for GGUF (default: ./exports/{model-name})",
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Training epochs (default: 3)"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)"
    )
    parser.add_argument(
        "--rank", type=int, default=8, help="LoRA rank (default: 8)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="Per-device batch size (default: 2)"
    )
    args = parser.parse_args()

    if args.model_name is None:
        args.model_name = f"{args.persona}-z-{args.interlocutor}"
    args.model_name = args.model_name.replace(" ", "-")

    if args.output is None:
        args.output = f"./models/{args.model_name}"

    print(f"[*] Model name: {args.model_name}")
    print(f"[*] Loading model: {args.model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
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

    formatted = []
    prompts = []
    completions = []
    for ex in raw_data:
        prompts.append(format_example(ex, args.persona))
        completions.append(ex["output"])

    dataset = Dataset.from_dict({"prompt": prompts, "completion": completions})
    dataset = dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]

    print(f"[*] Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        max_seq_length=1024,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="no",
            output_dir="./lora-checkpoints",
            report_to="none",
            dataset_kwargs={"response_template": "[/INST]"},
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
    samples = [_make_few_shot(p, c) for p, c in zip(prompts[:3], completions[:3])]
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
