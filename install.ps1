param(
    [switch]$Help,
    [switch]$CI
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# CI: add --break-system-packages for Alpine/Debian systems
$pipOpts = @("--quiet")
if ($CI) { $pipOpts += "--break-system-packages" }

function Step($s) { Write-Host "`n==============================`n  $s`n==============================" -ForegroundColor Cyan }
function Ok($s) { Write-Host "  [+] $s" -ForegroundColor Green }
function Fail($s) { Write-Host "  [!] $s" -ForegroundColor Red }
function ExitOrWait { if ($CI) { exit 1 } else { Read-Host "Enter aby wyjsc"; exit 1 } }

if ($Help) {
    Write-Host @"

  install.ps1 - instaluje zaleznosci

  Uzycie: .\install.ps1

  Instaluje:
    - Python (pip install -r requirements.txt)
    - Node.js (npm install)
    - Tworzy katalogi exports/ models/ reports/
    - Tworzy domyslny config.json

  Po instalacji:
    .\train.ps1       - trenuj model
    .\test-bot.ps1    - testuj
    .\start-bot.ps1   - uruchom na zywo

"@
    return
}

Write-Host "`n  WhatsApp Bot - Instalator`n" -ForegroundColor Yellow

# --- dependencies ---
Step "Sprawdzanie zaleznosci"
$ok = $true

if (Get-Command python -ErrorAction SilentlyContinue) {
    Ok "Python: $(python --version 2>&1)"
} else { Fail "Python nie znaleziony"; $ok = $false }

if (Get-Command node -ErrorAction SilentlyContinue) {
    Ok "Node.js: $(node --version)"
} else { Fail "Node.js nie znaleziony"; $ok = $false }

if ($CI) {
    Ok "CI mode: skipping Ollama check"
} elseif (Get-Command ollama -ErrorAction SilentlyContinue) {
    Ok "Ollama: $(ollama --version 2>&1)"
} else {
    Write-Host "  [!] Ollama nie znaleziona - instaluje..." -ForegroundColor Yellow
    try {
        winget install Ollama.Ollama 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Ok "Ollama zainstalowana przez winget"
        } else {
            throw "winget exit code: $LASTEXITCODE"
        }
    } catch {
        Fail "Nie udalo sie zainstalowac Ollamy przez winget."
        Write-Host "      Zainstaluj recznie: https://ollama.com/download" -ForegroundColor Yellow
        $ok = $false
    }
}

if (!$ok) { ExitOrWait }

# --- runtime pip ---
Step "Python - zależności runtime"
pip install -r requirements.txt @pipOpts
if ($LASTEXITCODE -ne 0) { Fail "pip install failed"; ExitOrWait }
Ok "pip install - gotowe"

# --- torch (skip in CI - no GPU, Alpine has no musllinux wheels) ---
Step "PyTorch"
if ($CI) {
    Write-Host "  CI mode: skipping PyTorch (Alpine has no prebuilt wheels)"
} else {
    Write-Host "  Sprawdzam czy torch ma CUDA + sm_120..."
    $cudaOk = $false
    try {
        python -c "import torch; assert 'sm_120' in torch.cuda.get_arch_list(), 'no sm_120'" 2>$null
        $cudaOk = $true
    } catch {}
    if (-not $cudaOk) {
        Write-Host "  Instaluje torch nightly z CUDA 13.2 (2.6GB)..." -ForegroundColor Yellow
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu132 --force-reinstall @pipOpts 2>&1
        if ($LASTEXITCODE -ne 0) { Fail "torch install failed"; ExitOrWait }
        Ok "torch nightly +cu132 zainstalowany"
    } else {
        Ok "torch CUDA OK - $(python -c 'import torch; print(torch.__version__)')"
    }
}

# --- bitsandbytes (skip in CI - no GPU) ---
if (-not $CI) {
    Write-Host "  Ustawiam BNB_CUDA_VERSION=130 dla bitsandbytes..."
    $env:BNB_CUDA_VERSION = "130"
    [System.Environment]::SetEnvironmentVariable("BNB_CUDA_VERSION", "130", "User")
    python -c "import bitsandbytes; print('bitsandbytes OK')" 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { Ok "bitsandbytes dziala z CUDA 13.0 DLL" } else { Fail "bitsandbytes blad"; exit 1 }
} else {
    Ok "CI mode: skipping bitsandbytes (no GPU)"
}

# --- cmake dla GGUF ---
Step "cmake (dla konwersji GGUF)"
try {
    $cmake = & { where cmake 2>$null } | Select-Object -First 1
    if (-not $cmake) { $cmake = Get-ChildItem "C:\Program Files\CMake\bin\cmake.exe" -ErrorAction Stop }
    $cmakeDir = Split-Path $cmake -Parent
    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
    if ($userPath -notlike "*$cmakeDir*") {
        [System.Environment]::SetEnvironmentVariable("Path", "$userPath;$cmakeDir", "User")
        $env:Path += ";$cmakeDir"
        Ok "cmake dodany do PATH: $cmakeDir"
    } else {
        Ok "cmake OK: $(& $cmake --version | Select-Object -First 1)"
    }
} catch {
    Write-Host "  [!] cmake nie znaleziony - konwersja GGUF nie zadziala" -ForegroundColor Yellow
    Write-Host "      Instaluj: winget install Kitware.CMake" -ForegroundColor Yellow
}

# --- treningowe pakiety ---
Step "Zależności treningowe"
if ($CI) {
    Write-Host "  CI mode: pip install transformers, datasets (bez unsloth - brak GPU)"
    pip install transformers datasets @pipOpts 2>&1
    if ($LASTEXITCODE -ne 0) { Fail "pip install failed"; exit 1 }
    python -c "from transformers import TrainingArguments; print('transformers OK')"
    if ($LASTEXITCODE -eq 0) { Ok "transformers gotowe" } else { Fail "import failed"; exit 1 }
} else {
    Write-Host "  Instaluje unsloth, peft, transformers..."
    pip install unsloth peft transformers accelerate bitsandbytes @pipOpts 2>&1
    python -c "from unsloth import FastLanguageModel; from peft import PeftModel; print('ALL OK')" 2>$null
    if ($LASTEXITCODE -eq 0) { Ok "unsloth + peft gotowe" } else { Fail "import failed"; exit 1 }
}

# --- npm ---
Step "Node.js - npm install"
npm install
if ($LASTEXITCODE -ne 0) { Fail "npm install failed"; ExitOrWait }
Ok "npm install - gotowe"

# --- dirs ---
foreach ($d in @("exports", "models", "reports")) {
    if (!(Test-Path $d)) { New-Item -ItemType Directory -Path $d | Out-Null; Ok "utworzono $d/" }
}

# --- config.json ---
if (!(Test-Path config.json)) {
    Step "Tworze domyslny config.json"
    $h = @{
        ollama_url     = "http://localhost:11434/api/chat"
        ollama_model   = ""
        model_path     = ""
        target_contact = ""
        persona_name   = ""
        history_size   = 20
        cache_size     = 100
        ntfy_topic     = ""
        temperature    = 0.7
        server_url     = "http://localhost:8000"
        max_new_tokens = 64
        max_seq_length = 1024
        inactivity_timeout_minutes = 15
    }
    $h | ConvertTo-Json | Set-Content config.json -Encoding UTF8
    Ok "config.json utworzony - edytuj go pozniej"
}

# --- settings.json ---
if (!(Test-Path settings.json)) {
    Step "Tworze domyslne settings.json"
    $settings = @{
        _schema_version = 2
        general = @{
            server_url = "http://localhost:8000"
            inactivity_timeout_minutes = 15
        }
        paths = @{
            exports_dir = "exports"
            models_dir = "models"
            reports_dir = "reports"
            dataset_file = "dataset.jsonl"
            lora_checkpoints_dir = "lora-checkpoints"
        }
        training = @{
            base_model = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
            alternative_base_model = "unsloth/mistral-nemo-instruct-2407-bnb-4bit"
            epochs = 3
            learning_rate = 0.0002
            rank = 8
            batch_size = 2
            gradient_accumulation_steps = 4
            warmup_steps = 10
            eval_steps = 50
            eval_split = 0.05
            context_window = 8
            min_context = 3
            response_template = "<|im_start|>assistant\n"
            lora_dropout = 0
            use_rslora = $false
            optimizer = "adamw_8bit"
            seed = 42
        }
        inference = @{
            temperature = 0.7
            max_new_tokens = 64
            max_seq_length = 1024
            top_p = 0.9
            use_unsloth = $false
            attn_implementation = "sdpa"
            load_in_4bit = $true
            inactivity_timeout_minutes = 15
            track_timing = $false
        }
        whatsapp = @{
            target_contact = ""
            persona_name = ""
            history_size = 20
            cache_size = 100
        }
        alerts = @{
            ntfy_topic = ""
        }
    }
    $settings | ConvertTo-Json -Depth 10 | Set-Content settings.json -Encoding UTF8
    Ok "settings.json utworzony - edytuj go aby zmienic domyslne parametry"
}

Write-Host "`n==============================`n  Instalacja gotowa!" -ForegroundColor Green
Write-Host "`n  Dalej:" -ForegroundColor Yellow
Write-Host "    .\train.ps1     - trenuj model"
Write-Host "    .\test-bot.ps1  - testuj"
Write-Host "    .\start-bot.ps1 - uruchom na zywo"
Write-Host "=============================="

