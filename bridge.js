const { Client, LocalAuth } = require("whatsapp-web.js");
const qrcode = require("qrcode-terminal");
const axios = require("axios");
const fs = require("fs");
const path = require("path");
const readline = require("readline");

const CONFIG = JSON.parse(
  fs.readFileSync(path.join(__dirname, "config.json"), "utf-8")
);

const SERVER_URL = CONFIG.server_url || "http://localhost:8000";
const TARGET_CONTACT = CONFIG.target_contact;
const PERSONA_NAME = CONFIG.persona_name;
const HISTORY_SIZE = CONFIG.history_size || 20;
const CACHE_SIZE = CONFIG.cache_size || 100;

// --- state ---
const conversationCache = new Map();
const humanMode = new Set();
let currentConv = null;
let replyingTo = null; // last received msg object for replying

const stallTimers = new Map(); // convId -> timeout
const stallContext = new Map(); // convId -> context for generating stalls
const loadingHistory = new Set(); // convId -> currently fetching history

async function sendStall(convId, chat) {
  if (!humanMode.has(convId)) return;
  try {
    const ctx = stallContext.get(convId) || [];
    const resp = await axios.post(
      `${SERVER_URL}/stall`,
      { conversation_id: convId, context: ctx.slice(-4) },
      { timeout: 30000 }
    );
    const msg = resp.data.stall || "Przepraszam, sekundę.";
    await chat.sendMessage(msg);
    writeAbove(`  [ZWŁOKA]: ${msg}`);
  } catch {
    const fallback = "Przepraszam, sekundę, zaraz wracam.";
    await chat.sendMessage(fallback).catch(() => {});
    writeAbove(`  [ZWŁOKA]: ${fallback}`);
  }
}

function startStalling(convId, chat) {
  stopStalling(convId);
  const tick = () => {
    sendStall(convId, chat);
    stallTimers.set(convId, setTimeout(tick, 30000));
  };
  stallTimers.set(convId, setTimeout(tick, 30000));
}

function stopStalling(convId) {
  if (stallTimers.has(convId)) {
    clearTimeout(stallTimers.get(convId));
    stallTimers.delete(convId);
  }
}

// --- readline ---
const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
  prompt: "",
});

function pauseInput() {
  rl.pause();
}

function resumeInput() {
  rl.resume();
}

function writeAbove(line) {
  // clear current line, write message, restore prompt
  readline.clearLine(process.stdout, 0);
  readline.cursorTo(process.stdout, 0);
  console.log(line);
}

function getCache(chatId) {
  if (!conversationCache.has(chatId)) {
    conversationCache.set(chatId, []);
  }
  return conversationCache.get(chatId);
}

function getLastMessages(chatId, n = 6) {
  const c = getCache(chatId);
  return c.slice(-n);
}

function shortPreview(text, max = 60) {
  return text.length > max ? text.slice(0, max) + "..." : text;
}

// --- commands ---
const COMMANDS = {
  "/bot": (args, convId) => {
    if (convId) {
      humanMode.delete(convId);
      stopStalling(convId);
      writeAbove(`[+] ${convId} → tryb AUTO`);
    } else {
      humanMode.clear();
      for (const id of stallTimers.keys()) stopStalling(id);
      writeAbove("[+] WSZYSTKIE konwersacje → tryb AUTO");
    }
  },
  "/human": (args, convId) => {
    if (convId) {
      humanMode.add(convId);
      writeAbove(`[+] ${convId} → tryb RĘCZNY`);
    } else {
      writeAbove("[!] Podaj konwersację: /human <id>");
    }
  },
  "/list": () => {
    writeAbove("--- Konwersacje ---");
    for (const [id, msgs] of conversationCache) {
      const mode = humanMode.has(id) ? "RĘCZNY" : "AUTO";
      const last = msgs.length > 0 ? msgs[msgs.length - 1].text : "(brak)";
      writeAbove(`  ${id} [${mode}] ${shortPreview(last)}`);
    }
    writeAbove("-------------------");
  },
  "/skip": () => {
    writeAbove("[+] Pomijam, czekam na następną wiadomość");
    currentConv = null;
    replyingTo = null;
  },
};

function handleCommand(line, convId) {
  const parts = line.trim().split(/\s+/);
  const cmd = parts[0].toLowerCase();
  const args = parts.slice(1);
  if (COMMANDS[cmd]) {
    COMMANDS[cmd](args, convId);
    return true;
  }
  return false;
}

// --- server ---
async function queryBot(chatId, messages, persona) {
  const t0 = Date.now();
  try {
    const resp = await axios.post(
      `${SERVER_URL}/chat`,
      { conversation_id: chatId, messages, persona: persona || "" },
      { timeout: 60000 }
    );
    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    writeAbove(`  [TIMING] server=${elapsed}s alarm=${resp.data.alarm}`);
    return resp.data;
  } catch (err) {
    writeAbove(`[!] Server error: ${err.message}`);
    return null;
  }
}

// --- prompt user for response ---
function promptHuman(convId) {
  currentConv = convId;
  humanMode.add(convId);
  const cache = getCache(convId);
  const last = cache.length > 0 ? cache[cache.length - 1] : null;

  writeAbove(`\n--- INTERWENCJA: ${convId} ---`);
  if (last) {
    writeAbove(`  ${last.author}: ${last.text}`);
  }
  writeAbove(`  (wpisz odpowiedź, /bot=auto, /skip=ignoruj, /list=konwersacje)`);
  writeAbove(`  Bot zwleka na WhatsApp – masz czas do namysłu.`);

  rl.question("  > ", async (input) => {
    const line = input.trim();
    if (!line) {
      if (humanMode.has(convId)) promptHuman(convId);
      return;
    }
    if (handleCommand(line, convId)) {
      if (humanMode.has(convId)) promptHuman(convId);
      return;
    }

    stopStalling(convId);

    try {
      if (replyingTo) {
        await replyingTo.reply(line);
      } else {
        const chat = await client.getChatById(convId);
        await chat.sendMessage(line);
      }
      writeAbove(`  [TY]: ${line}`);
      getCache(convId).push({ author: PERSONA_NAME || "Ty", text: line });

      writeAbove(`  [+] Wysłano. /bot=auto, Enter=dalej jako człowiek`);
      rl.question("  > ", (next) => {
        if (handleCommand(next.trim(), convId)) {
          // handled
        }
        if (humanMode.has(convId)) promptHuman(convId);
      });
    } catch (err) {
      writeAbove(`[!] Błąd wysyłania: ${err.message}`);
      if (humanMode.has(convId)) promptHuman(convId);
    }
  });
}

// --- handle incoming message ---
async function onMessage(msg) {
  if (msg.fromMe) return;

  const chat = await msg.getChat();
  const contact = await msg.getContact();
  const contactName = contact.name || contact.pushname || contact.number;

  if (TARGET_CONTACT) {
    const match =
      contactName === TARGET_CONTACT ||
      contact.number === TARGET_CONTACT ||
      (contact.id && contact.id.user === TARGET_CONTACT);
    if (!match) return;
  }
  if (msg.type !== "chat") return;

  const convId = chat.id._serialized;
  const cache = getCache(convId);

  // cold start for this conversation → fetch recent history from WhatsApp
  if (cache.length === 0 && !loadingHistory.has(convId)) {
    loadingHistory.add(convId);
    try {
      const history = await chat.fetchMessages({ limit: HISTORY_SIZE });
      for (const m of history.reverse()) {
        if (m.fromMe) {
          cache.push({ author: PERSONA_NAME || "Bot", text: m.body });
        } else {
          const c = await m.getContact();
          const name = c.name || c.pushname || c.number;
          cache.push({ author: name, text: m.body });
        }
      }
      writeAbove(`[+] Wczytano ${history.length} ostatnich wiadomości dla ${convId}`);
    } catch (err) {
      writeAbove(`[!] Nie udało się wczytać historii: ${err.message}`);
    } finally {
      loadingHistory.delete(convId);
    }
  } else if (cache.length === 0 && loadingHistory.has(convId)) {
    // another message arrived while history was being fetched; wait briefly then proceed
    await new Promise((r) => setTimeout(r, 2000));
  }

  cache.push({ author: contactName, text: msg.body });
  while (cache.length > CACHE_SIZE) cache.shift();

  writeAbove(`\n[${contactName}]: ${msg.body}`);

  // human mode → prompt user
  if (humanMode.has(convId)) {
    replyingTo = msg;
    promptHuman(convId);
    return;
  }

  // auto mode → query bot
  const t_recv = Date.now();
  const result = await queryBot(convId, cache, PERSONA_NAME);
  if (!result) return;
  const t_reply = Date.now();
  const serverTime = ((t_reply - t_recv) / 1000).toFixed(2);

  if (result.alarm) {
    writeAbove(`[ALARM] ${result.analysis || "bot wymaga interwencji"}`);
    writeAbove(`[BOT]: ${result.reply}`);
  } else {
    writeAbove(`[BOT]: ${result.reply}`);
  }

  await chat.sendStateTyping();
  await new Promise((r) => setTimeout(r, 1000 + Math.random() * 2000));

  try {
    await msg.reply(result.reply);
    const t_sent = Date.now();
    const sentTime = ((t_sent - t_reply) / 1000).toFixed(2);
    const totalTime = ((t_sent - t_recv) / 1000).toFixed(2);
    writeAbove(`  [TIMING] bridge_recv_to_reply=${serverTime}s reply_to_sent=${sentTime}s total=${totalTime}s`);
    cache.push({ author: PERSONA_NAME || "Bot", text: result.reply });
    while (cache.length > CACHE_SIZE) cache.shift();
  } catch (err) {
    writeAbove(`[!] Reply error: ${err.message}`);
    return;
  }

  // if alarm → stall on WhatsApp + enter intervention mode
  if (result.alarm) {
    replyingTo = msg;
    stallContext.set(convId, getCache(convId));
    startStalling(convId, chat);
    promptHuman(convId);
  }
}

// --- whatsapp client ---
const client = new Client({
  authStrategy: new LocalAuth(),
  puppeteer: { headless: true, args: ["--no-sandbox"] },
});

client.on("qr", (qr) => {
  qrcode.generate(qr, { small: true });
  console.log("Scan QR with WhatsApp on your phone.");
});

client.on("ready", () => {
  console.log("[+] WhatsApp client ready");
  console.log("[*] Komendy: /bot=auto /human=reczny /list=pokaz /skip=pomin");
  console.log("[*] Po alarmie możesz od razu odpisać jako człowiek.\n");
});

client.on("message_create", onMessage);
client.on("disconnected", (reason) => {
  writeAbove("[-] Disconnected: " + reason);
});

// --- shutdown ---
async function requestReports() {
  if (conversationCache.size === 0) return;
  writeAbove(`\n[*] Zamykanie – raporty dla ${conversationCache.size} konwersacji...`);
  for (const [convId] of conversationCache) {
    try {
      await axios.post(
        `${SERVER_URL}/report/${encodeURIComponent(convId)}`,
        {},
        { timeout: 120000 }
      );
      writeAbove(`  [+] Raport: ${convId}`);
    } catch (e) {
      // ignore
    }
  }
}

async function gracefulShutdown() {
  writeAbove("\n[*] Zamykanie...");
  await requestReports();
  rl.close();
  await new Promise((r) => setTimeout(r, 1000));
  await client.destroy().catch(() => {});
  process.exit(0);
}

process.on("SIGINT", gracefulShutdown);
process.on("SIGTERM", gracefulShutdown);

client.initialize();
