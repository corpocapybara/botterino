param(
    [string]$ChatFile,
    [string]$Persona,
    [string]$Interlocutor,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# bitsandbytes: RTX 5060 (CUDA 13.2) wymaga starszej DLL
$env:BNB_CUDA_VERSION = "130"
# fused cross-entropy loss: torch nightly moze zwracac bledne mem_get_info
$env:UNSLOTH_CE_LOSS_TARGET_GB = "1.0"

function Step($s) { Write-Host "`n==============================`n  $s`n==============================" -ForegroundColor Cyan }
function Ok($s) { Write-Host "  [+] $s" -ForegroundColor Green }

if ($Help) {
    Write-Host "`n  train.ps1 - trenuje model na podstawie exportu WhatsApp"
    Write-Host "`n  Uzycie:"
    Write-Host "    .\train.ps1                                              # interaktywnie"
    Write-Host '    .\train.ps1 -ChatFile chat.txt -Persona "Ja" -Interlocutor "Ktos"'
    Write-Host "`n  Parametry:"
    Write-Host "    -ChatFile       sciezka do exportu WhatsApp (.txt)"
    Write-Host "    -Persona        twoje imie w czacie"
    Write-Host "    -Interlocutor   imie rozmowcy"
    Write-Host "    -Help           ta pomoc"
    Write-Host ""
    return
}

# --- 1. znajdz plik ---
if (!$ChatFile) {
    $lookup = @(Get-ChildItem -Path exports -Filter "*.txt" -ErrorAction SilentlyContinue)
    if ($lookup.Count -eq 0) { $lookup = @(Get-ChildItem -Filter "*.txt" | Where-Object { $_.Name -ne "requirements.txt" }) }
    if ($lookup.Count -eq 0) {
        $ChatFile = Read-Host "Podaj sciezke do exportu WhatsApp (.txt)"
    } elseif ($lookup.Count -eq 1) {
        $ChatFile = $lookup[0].FullName
        Write-Host "  Znaleziono: $ChatFile" -ForegroundColor Yellow
    } else {
        Write-Host "  Znalezione pliki .txt:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $lookup.Count; $i++) {
            Write-Host "  $i) $($lookup[$i].Name)"
        }
        $sel = Read-Host "Wybor (numer)"
        $ChatFile = $lookup[[int]$sel].FullName
    }
}

if (!(Test-Path $ChatFile)) { Write-Host "[!] Plik nie istnieje: $ChatFile" -ForegroundColor Red; exit 1 }

# --- 2. parsuj i pokaz autorow ---
Step "Parsowanie czatu"

$parseTmp = "$env:TEMP\_parse_test.jsonl"
$parseOut = python src/parse_chat.py $ChatFile --persona "___dummy___" --output $parseTmp --stats 2>&1
if ($LASTEXITCODE -ne 0) { Write-Host $parseOut; exit 1 }

# extract author list from parse output
$authors = @()
$in_authors = $false
$parseStr = $parseOut | Out-String
foreach ($line in ($parseStr -split "`n")) {
    if ($line -match "Authors found") { $in_authors = $true; continue }
    if ($in_authors) {
        if ($line -match "Training examples") { break }
        if ($line -match "^\s+(.+?): (\d+)") {
            $aName = $matches[1]
            $aCount = [int]$matches[2]
            $authors += $aName
        }
    }
}

Remove-Item $parseTmp -ErrorAction SilentlyContinue

if ($authors.Count -eq 0) {
    Write-Host "[!] Nie znaleziono autorow. Sprawdz format pliku." -ForegroundColor Red
    exit 1
}

Write-Host "`n  Autorzy w czacie:" -ForegroundColor Yellow
for ($i = 0; $i -lt $authors.Count; $i++) {
    Write-Host "  $i) $($authors[$i])"
}

# --- 3. wybierz personę i interlokutora ---
if (!$Persona) {
    $sel = Read-Host "`nKogo ma udawac bot? (numer)"
    $Persona = $authors[[int]$sel]
}
if (!$Interlocutor) {
    $remaining = @()
    foreach ($a in $authors) { if ($a -ne $Persona) { $remaining += $a } }
    if ($remaining.Count -eq 1) {
        $Interlocutor = $remaining[0]
        Write-Host "  Rozmowca: $Interlocutor" -ForegroundColor Yellow
    } else {
        Write-Host "`nWybierz rozmowce:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $remaining.Count; $i++) {
            Write-Host "  $i) $($remaining[$i])"
        }
        $sel = Read-Host "Wybor (numer)"
        $Interlocutor = $remaining[[int]$sel]
    }
}

$modelName = "$Persona-z-$Interlocutor" -replace ' ', '-'
Write-Host "`n  Model: $modelName" -ForegroundColor Green

# --- 4. generuj dataset ---
Step "Generowanie datasetu"
python src/parse_chat.py $ChatFile --persona $Persona --output dataset.jsonl --stats
if ($LASTEXITCODE -ne 0) { exit 1 }

# --- 5. wybierz model bazowy ---
Step "Wybor modelu bazowego"

# Read defaults from settings.json
$settingsFile = "settings.json"
$defaultBase = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
$altBase = "unsloth/mistral-nemo-instruct-2407-bnb-4bit"
if (Test-Path $settingsFile) {
    $settings = Get-Content $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($settings.training.base_model) { $defaultBase = $settings.training.base_model }
    if ($settings.training.alternative_base_model) { $altBase = $settings.training.alternative_base_model }
}

Write-Host "  1) $altBase (12B, ~7GB VRAM)"
Write-Host "  2) $defaultBase (7B, ~4.5GB VRAM, zalecany dla 8GB GPU)"
$baseChoice = Read-Host "Wybor [1/2] (domyslnie 2)"
$baseModel = $defaultBase
if ($baseChoice -eq "1") { $baseModel = $altBase }

# --- 6. zainstaluj zależności treningowe ---
Step "Sprawdzanie zależności treningowych"
$torchOk = $true
try { python -c "import torch" 2>&1 | Out-Null } catch { $torchOk = $false }

if (-not $torchOk) {
    Write-Host "  Instaluje torch z CUDA (2.6GB download)..." -ForegroundColor Yellow
    pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --quiet 2>&1
    Write-Host "  Instaluje unsloth, transformers..." -ForegroundColor Yellow
    pip install unsloth transformers datasets trl peft accelerate bitsandbytes --quiet 2>&1
} else {
    $cudaCheck = python -c "import torch; print(torch.cuda.is_available())" 2>&1
    if ($cudaCheck -ne "True") {
        Write-Host "  torch CPU-only, nadpisuje CUDA wersja..." -ForegroundColor Yellow
        pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --quiet 2>&1
    }
}
# pip moze zwrocic exit code !=0 przy konfliktach zależności (non-fatal),
# wiec sprawdzamy faktyczny rezultat
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] CUDA nie dostepna w torch. Sprobuj recznie:" -ForegroundColor Red
    Write-Host "    pip install torch --index-url https://download.pytorch.org/whl/cu126" -ForegroundColor Yellow
    exit 1
}
python -c "import torch; print(f'torch {torch.__version__} CUDA:{torch.cuda.is_available()}')"

# --- 7. fine-tuning ---
Step "Fine-tuning LoRA - to zajmie 30-60 min"

# Read training params from settings.json
$epochs = 3
$lr = 0.0002
$batch = 2
if (Test-Path $settingsFile) {
    $settings = Get-Content $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($settings.training.epochs) { $epochs = $settings.training.epochs }
    if ($settings.training.learning_rate) { $lr = $settings.training.learning_rate }
    if ($settings.training.batch_size) { $batch = $settings.training.batch_size }
}

python src/train_lora.py --dataset dataset.jsonl --persona $Persona --interlocutor $Interlocutor --model-name $modelName --model $baseModel --epochs $epochs --lr $lr --batch-size $batch

if ($LASTEXITCODE -ne 0) { Write-Host "[!] Fine-tuning nieudany" -ForegroundColor Red; exit 1 }

# --- 8. import do Ollamy ---
$exportDir = "models/$modelName"
if (Test-Path "$exportDir/Modelfile") {
    Step "Rejestracja modelu w Ollamie"
    Push-Location $exportDir
    ollama create $modelName -f Modelfile
    if ($LASTEXITCODE -eq 0) {
        Ok "Model '$modelName' utworzony!"
        Write-Host "`n  Test: ollama run $modelName 'Czesc, jak sie masz?'" -ForegroundColor Yellow
        Write-Host "  Test: .\test-bot.ps1 -ChatFile $ChatFile`n" -ForegroundColor Yellow
    } else {
        Write-Host "[!] ollama create failed. Zrob recznie:" -ForegroundColor Red
        Write-Host "    cd $exportDir"
        Write-Host "    ollama create $modelName -f Modelfile"
    }
    Pop-Location
}

Ok "Gotowe!"
