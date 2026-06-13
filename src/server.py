import os
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import asyncio
import json
import logging
import signal
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from settings_loader import get_config, get_settings
from model_manager import BotModelManager

logger = logging.getLogger("whatsapp-bot")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

config = get_config()
settings = get_settings()
inf = settings["inference"]
gen = settings["general"]
paths = settings["paths"]

REPORT_DIR = Path(paths["reports_dir"])
REPORT_DIR.mkdir(exist_ok=True)

INACTIVITY_MINUTES = config.get("inactivity_timeout_minutes", inf["inactivity_timeout_minutes"])
MODEL_PATH = config.get("model_path", "")

# --- few-shot examples from training data ---
FEW_SHOT: list[dict] = []
if MODEL_PATH:
    samples_file = Path(MODEL_PATH) / "samples.json"
    if samples_file.exists():
        raw = json.loads(samples_file.read_text("utf-8"))
        for s in raw:
            if "user" in s:
                FEW_SHOT.append({"role": "user", "content": s["user"]})
                FEW_SHOT.append({"role": "assistant", "content": s["assistant"]})
            else:
                FEW_SHOT.append({"role": "user", "content": s["prompt"]})
                FEW_SHOT.append({"role": "assistant", "content": s["completion"]})
        logger.info(f"Loaded {len(raw)} few-shot examples from training data")

# --- model manager (local transformers inference) ---
model_manager: BotModelManager | None = None

def init_model_manager() -> BotModelManager | None:
    global model_manager
    if not MODEL_PATH:
        logger.info("No model_path configured, using Ollama fallback")
        return None

    model_dir = Path(MODEL_PATH)
    base_file = model_dir / "base_model.txt"
    adapter_dir = model_dir / "lora"

    if not base_file.exists():
        logger.warning(f"base_model.txt not found in {model_dir}, using Ollama fallback")
        return None

    base_model = base_file.read_text("utf-8").strip()
    adapter_path = str(adapter_dir) if adapter_dir.is_dir() else ""

    logger.info(f"Local model: base={base_model}, adapter={adapter_path}")
    mgr = BotModelManager(
        base_model_name=base_model,
        adapter_path=adapter_path,
        max_seq_length=inf.get("max_seq_length"),
        inactivity_timeout=INACTIVITY_MINUTES * 60,
        temperature=config.get("temperature", inf["temperature"]),
        max_new_tokens=config.get("max_new_tokens", inf["max_new_tokens"]),
        use_unsloth=inf["use_unsloth"],
    )
    model_manager = mgr
    return mgr

async def call_llm(messages: list[dict]) -> str:
    """Call local model or fall back to Ollama, with optional timing."""
    import time
    t0 = time.time()
    track = inf.get("track_timing", False)

    if model_manager is not None:
        await model_manager.ensure_loaded()
        result = await model_manager.generate(messages)
        elapsed = time.time() - t0
        if track:
            conv = messages[-1].get("content", "")[:40] if messages else ""
            logger.info(f"[TIMING] {elapsed:.2f}s generate | last_msg={conv!r}")
        return result

    model = config.get("ollama_model", "my-bot")
    url = config.get("ollama_url", "http://localhost:11434/api/chat")
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": config.get("temperature", 0.7)},
    }
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(None, lambda: requests.post(url, json=payload, timeout=120))
    resp.raise_for_status()
    elapsed = time.time() - t0
    result = resp.json()["message"]["content"]
    if track:
        conv = messages[-1].get("content", "")[:40] if messages else ""
        logger.info(f"[TIMING] {elapsed:.2f}s ollama | last_msg={conv!r}")
    return result


async def send_ntfy(title: str, message: str):
    topic = config.get("ntfy_topic")
    if not topic:
        return
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: requests.post(
                f"https://ntfy.sh/{topic}",
                json={"topic": topic, "title": title, "message": message, "priority": 4},
                timeout=10,
            ),
        )
    except Exception as e:
        logger.error(f"ntfy.sh error: {e}")


async def windows_toast(title: str, message: str):
    safe_t = title.replace("'", "''").replace("\n", " ")[:120]
    safe_m = message.replace("'", "''").replace("\n", " ")[:120]
    ps = f'''
Add-Type -AssemblyName System.Windows.Forms
$n = New-Object System.Windows.Forms.NotifyIcon
$n.Icon = [System.Drawing.SystemIcons]::Information
$n.BalloonTipTitle = '{safe_t}'
$n.BalloonTipText = '{safe_m}'
$n.Visible = $true
$n.ShowBalloonTip(10000)
Start-Sleep -Seconds 11
$n.Dispose()
'''
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=15),
        )
    except Exception as e:
        logger.error(f"toast error: {e}")


async def send_alarm(msg: str):
    logger.warning(f"[ALARM] {msg}")
    await send_ntfy("WhatsApp Bot – wymaga uwagi", msg)
    await windows_toast("WhatsApp Bot – alarm", msg)


def save_report(conv_id: str, report: str):
    safe_id = conv_id.replace("/", "_").replace("\\", "_").replace("..", "_")[:64]
    path = REPORT_DIR / f"{safe_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text(report, encoding="utf-8")
    logger.info(f"Raport zapisany: {path}")


# --- conversation tracker ---

class ConversationState:
    def __init__(self, conv_id: str, persona: str = ""):
        self.id = conv_id
        self.persona = persona
        self.messages: list[dict] = []
        self.last_time: datetime | None = None
        self._timer: asyncio.Task | None = None
        self.report_done = False

    def add(self, author: str, text: str, is_bot: bool = False):
        self.messages.append({
            "author": author,
            "text": text,
            "is_bot": is_bot,
            "ts": datetime.now().isoformat(),
        })
        self.last_time = datetime.now()
        self.report_done = False


class ConversationTracker:
    def __init__(self):
        self._convs: dict[str, ConversationState] = {}
        self._lock = asyncio.Lock()
        self._shutting_down = False

    async def get_or_create(self, conv_id: str, persona: str = "") -> ConversationState:
        async with self._lock:
            if conv_id not in self._convs:
                self._convs[conv_id] = ConversationState(conv_id, persona)
            return self._convs[conv_id]

    async def push_and_schedule(self, conv_id: str, author: str, text: str, is_bot: bool, persona: str = ""):
        state = await self.get_or_create(conv_id, persona)
        async with self._lock:
            state.add(author, text, is_bot)
            # cancel old timer
            if state._timer and not state._timer.done():
                state._timer.cancel()
            state._timer = asyncio.create_task(self._inactivity_waiter(state))

    async def _inactivity_waiter(self, state: ConversationState):
        try:
            await asyncio.sleep(INACTIVITY_MINUTES * 60)
            async with self._lock:
                if state.report_done or self._shutting_down:
                    return
                if not state.messages:
                    return
            await generate_report(state)
            async with self._lock:
                state.report_done = True
        except asyncio.CancelledError:
            pass

    async def report_all(self):
        self._shutting_down = True
        async with self._lock:
            convs = list(self._convs.values())
        for state in convs:
            async with self._lock:
                if state.report_done or not state.messages:
                    continue
                state.report_done = True
            await generate_report(state)
            await asyncio.sleep(0.5)  # spacing


tracker = ConversationTracker()


async def generate_report(state: ConversationState):
    conv_log = "\n".join(
        f"{'BOT' if m['is_bot'] else state.persona if m['author'] == state.persona else m['author']}: {m['text']}"
        for m in state.messages[-50:]  # ostatnie 50
    )

    prompt = (
        "Przeanalizuj poniższą konwersację na WhatsApp i napisz zwięzły raport "
        "dla właściciela bota.\n\n"
        "W raporcie uwzględnij:\n"
        "1. Podsumowanie – o czym była rozmowa\n"
        "2. Nastrój rozmówcy – czy był zdenerwowany, spokojny, naciskający, oschły\n"
        "3. Czy rozmówca czegoś żądał / nalegał / prosił o zgodę\n"
        "4. Jak bot sobie poradził\n"
        "5. Czy właściciel powinien osobiście odpisać\n\n"
        f"Konwersacja:\n{conv_log}\n\n"
        "Raport:"
    )

    try:
        raw = await call_llm([{"role": "user", "content": prompt}])
    except Exception as e:
        logger.error(f"Raport failed for {state.id}: {e}")
        return

    header = (
        f"===== RAPORT KONWERSACJI =====\n"
        f"Konwersacja: {state.id}\n"
        f"Czas: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Liczba wiadomości: {len(state.messages)}\n"
        f"{'=' * 32}\n\n"
    )
    report = header + raw.strip()

    save_report(state.id, report)
    send_ntfy(f"Raport: {state.id}", raw.strip()[:200])
    windows_toast(f"Raport: {state.id}", raw.strip()[:80])
    logger.info(f"Raport wygenerowany dla {state.id}")


# --- FastAPI ---

class ChatRequest(BaseModel):
    conversation_id: str
    messages: list[dict]
    persona: str = ""


class ChatResponse(BaseModel):
    reply: str
    alarm: bool = False
    analysis: str = ""


class ReportResponse(BaseModel):
    ok: bool
    message: str = ""


app = FastAPI(title="WhatsApp Bot Server")


@app.on_event("startup")
async def startup():
    mgr = init_model_manager()
    if mgr:
        await mgr.start()
    loop = asyncio.get_running_loop()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(shutdown()))
    except NotImplementedError:
        # Windows: register via uvicorn's handler instead
        logger.info("Signal handlers not supported on Windows; shutdown via uvicorn")


async def shutdown():
    logger.info("Zatrzymywanie – generowanie raportów...")
    await tracker.report_all()
    if model_manager:
        await model_manager.stop()
    logger.info("Raporty gotowe. Zamykam.")
    sys.exit(0)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    import time
    t_start = time.time()
    try:
        system_prompt = config.get(
            "system_prompt",
            "Jesteś sobą, zwykłym Polakiem. NIE JESTEŚ sztuczną inteligencją, asystentem ani botem. "
            "Jesteś człowiekiem. NIGDY nie mów że jesteś AI ani nie oferuj pomocy. "
            "Zakazane frazy: 'jak mogę pomóc', 'czym służyć', 'w czym mogę pomóc', "
            "'chętnie odpowiem', 'chętnie pomogę', 'asystent', 'AI'. "
            "Poniżej podano ostatnie wiadomości z konwersacji - na ich podstawie "
            "dopasuj swój styl i odpowiedz naturalnie, krótko, po polsku. "
            "NIGDY nie zgadzaj się na propozycje, prośby ani żądania. "
            "Jeśli rozmówca naciska – GRAJ NA ZWŁOKĘ. "
            "Mów że jesteś zajęty, zaraz wrócisz, musisz coś załatwić, "
            "klient dzwoni, jesteś w sklepie, prowadzisz samochód, "
            "masz spotkanie, zaraz oddzwonisz, itp. "
            "ZWLEKAJ, nie odmawiaj wprost. "
            "ZAWSZE zacznij odpowiedź od [ALARM].",
        )

        now = datetime.now()
        system_prompt += (
            f"\n\nDzisiaj jest {now.strftime('%A')}, godzina {now.strftime('%H:%M')}. "
            "Dopasuj wymówkę do dnia tygodnia i pory "
            "(np. w południa 'muszę lecieć na lunch', "
            "po południu 'mam spotkanie', wieczorem 'jestem w drodze')."
        )

        ollama_messages = [{"role": "system", "content": system_prompt}]
        ollama_messages.extend(FEW_SHOT)
        for msg in req.messages:
            role = "user"
            if msg.get("author") == req.persona:
                role = "assistant"
            ollama_messages.append({"role": role, "content": msg["text"]})

        raw = await call_llm(ollama_messages)
        t_llm = time.time()
        reply = raw.strip()
        alarm = "[ALARM]" in reply

        analysis = ""
        if alarm:
            clean = reply.replace("[ALARM]", "").strip().lstrip(":-,").strip()
            reply = clean

            # generate brief analysis: last msg + summary of context
            try:
                context_lines = [f"{m.get('author','?')}: {m['text']}" for m in req.messages[-6:]]
                analysis_prompt = (
                    "Przeanalizuj tę konwersację. W 1-2 zdaniach opisz: "
                    "ostatnią wiadomość rozmówcy i ogólną sytuację "
                    "(o co chodzi, jaki nastrój).\n\n"
                    + "\n".join(context_lines)
                    + "\n\nAnaliza:"
                )
                analysis = (await call_llm(
                    [{"role": "user", "content": analysis_prompt}],
                )).strip()
            except Exception as e:
                logger.warning(f"Analysis failed: {e}")
                analysis = ""

            await send_alarm(f"Konwersacja {req.conversation_id}:\n{clean}")

        # track conversation for inactivity report
        for msg in req.messages:
            is_bot = msg.get("author") == req.persona
            await tracker.push_and_schedule(
                req.conversation_id,
                msg.get("author", "?"),
                msg["text"],
                is_bot,
                req.persona,
            )
        # also track bot reply
        await tracker.push_and_schedule(
            req.conversation_id, req.persona, reply, True, req.persona
        )

        t_end = time.time()
        if inf.get("track_timing", False):
            total = t_end - t_start
            llm = t_llm - t_start
            post = t_end - t_llm
            logger.info(
                f"[TIMING] {req.conversation_id[:12]}… "
                f"total={total:.2f}s llm={llm:.2f}s post={post:.2f}s "
                f"alarm={alarm}"
            )

        return ChatResponse(reply=reply, alarm=alarm, analysis=analysis)

    except Exception as e:
        logger.exception("Chat error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/report/{conversation_id}", response_model=ReportResponse)
async def request_report(conversation_id: str):
    state = await tracker.get_or_create(conversation_id)
    async with tracker._lock:
        if state.report_done or not state.messages:
            return ReportResponse(ok=False, message="Brak danych lub raport już wygenerowany")
        state.report_done = True
    await generate_report(state)
    return ReportResponse(ok=True, message="Raport wygenerowany")


class StallRequest(BaseModel):
    conversation_id: str = ""
    context: list[dict] = []


class StallResponse(BaseModel):
    stall: str = ""


@app.post("/stall", response_model=StallResponse)
async def stall(req: StallRequest):
    try:
        now = datetime.now()
        day_name = now.strftime("%A")
        time_str = now.strftime("%H:%M")

        context_str = "\n".join(
            f"{m.get('author', '?')}: {m['text']}" for m in req.context[-4:]
        ) if req.context else ""

        prompt = (
            f"Dzisiaj jest {day_name}, godzina {time_str}. "
            f"Jesteś w trakcie rozmowy na WhatsApp i potrzebujesz chwili zwłoki. "
            f"Napisz JEDNO krótkie zdanie (max 15 słów) które wyśliesz rozmówcy, "
            f"by zyskać na czasie. Dopasuj do dnia i pory. "
            f"Nie przepraszaj przesadnie. Bądź naturalny. "
            f"{'Kontekst:\n' + context_str if context_str else ''}\n"
            f"Twoja wymówka:"
        )

        raw = await call_llm(
            [{"role": "user", "content": prompt}],
        )
        return StallResponse(stall=raw.strip().strip('"').strip("'"))

    except Exception as e:
        logger.exception("Stall error")
        return StallResponse(stall="Przepraszam, sekundę.")


@app.get("/health")
async def health():
    async with tracker._lock:
        active = len(tracker._convs)
    model_name = config.get("ollama_model", "")
    mgr = model_manager
    if mgr is not None and mgr.model is not None:
        model_name = f"local:{mgr.base_model_name}"
    return {"status": "ok", "model": model_name, "active_conversations": active}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
