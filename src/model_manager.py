import asyncio
import logging
import os
import time

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

logging.getLogger("torch.utils._pytree").setLevel(logging.ERROR)
logging.getLogger("bitsandbytes.cextension").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_attn_mask_utils").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.WARNING)

import torch

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import unsloth
    _HAS_UNSLOTH = True
except ImportError:
    _HAS_UNSLOTH = False

logger = logging.getLogger(__name__)


class BotModelManager:
    def __init__(
        self,
        base_model_name: str,
        adapter_path: str,
        max_seq_length: int | None = None,
        inactivity_timeout: float = 900.0,
        temperature: float = 0.7,
        max_new_tokens: int = 64,
        use_unsloth: bool = False,
    ):
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.max_seq_length = max_seq_length
        self.inactivity_timeout = inactivity_timeout
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.use_unsloth = use_unsloth

        self.model = None
        self.tokenizer = None
        self.last_used = 0.0
        self._lock = asyncio.Lock()
        self._bg_task = None

    async def start(self):
        self._bg_task = asyncio.create_task(self._unload_loop())

    async def stop(self):
        if self._bg_task:
            self._bg_task.cancel()
            self._bg_task = None
        async with self._lock:
            self.unload()

    async def ensure_loaded(self):
        async with self._lock:
            if self.model is None:
                logger.info("Cold start: loading model...")
                loop = asyncio.get_event_loop()
                t0 = time.time()
                await loop.run_in_executor(None, self._load)
                logger.info(f"Model loaded in {time.time()-t0:.1f}s")
            self.last_used = time.time()

    def _load(self):
        if self.use_unsloth:
            self._load_unsloth()
        else:
            self._load_sdpa()

    def _load_sdpa(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = (
                "{%- for message in messages %}"
                "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
                "{%- endfor %}"
                "{%- if add_generation_prompt %}"
                "{{- '<|im_start|>assistant\n' }}"
                "{%- endif %}"
            )
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            device_map="auto",
            attn_implementation="sdpa",
            dtype=torch.bfloat16,
        )
        if os.path.isdir(self.adapter_path):
            self.model = PeftModel.from_pretrained(model, self.adapter_path)
        else:
            self.model = model
        self.model.eval()

    def _load_unsloth(self):
        model, self.tokenizer = unsloth.FastLanguageModel.from_pretrained(
            model_name=self.base_model_name,
            max_seq_length=self.max_seq_length or 1024,
            dtype=None,
            load_in_4bit=True,
        )
        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = (
                "{%- for message in messages %}"
                "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
                "{%- endfor %}"
                "{%- if add_generation_prompt %}"
                "{{- '<|im_start|>assistant\n' }}"
                "{%- endif %}"
            )
        if os.path.isdir(self.adapter_path):
            self.model = PeftModel.from_pretrained(model, self.adapter_path)
        else:
            self.model = model
        unsloth.FastLanguageModel.for_inference(self.model)
        self.model.eval()

    def unload(self):
        if self.model is not None:
            logger.info("Unloading model from GPU")
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            torch.cuda.empty_cache()

    async def generate(self, messages: list[dict]) -> str:
        async with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("Model not loaded")
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    max_length=None,
                )
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )
            self.last_used = time.time()
        return response.strip()

    async def _unload_loop(self):
        try:
            while True:
                await asyncio.sleep(60)
                if self.model is not None:
                    idle = time.time() - self.last_used
                    if idle > self.inactivity_timeout:
                        logger.info(f"Idle for {idle:.0f}s, unloading")
                        async with self._lock:
                            self.unload()
        except asyncio.CancelledError:
            pass
