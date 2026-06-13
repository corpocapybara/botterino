param(
    [string]$Model,
    [string]$Contact,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

function Step($s) { Write-Host "`n==============================`n  $s`n==============================" -ForegroundColor Cyan }
function Ok($s) { Write-Host "  [+] $s" -ForegroundColor Green }

if ($Help) {
    Write-Host "`n  start-bot.ps1 - uruchamia bota WhatsApp"
    Write-Host "`n  Uzycie:"
    Write-Host "    .\start-bot.ps1                        # interaktywnie"
    Write-Host '    .\start-bot.ps1 -Model "Ja-z-Ktos" -Contact "Imie"'
    Write-Host "`n  Parametry:"
    Write-Host "    -Model      nazwa wytrenowanego modelu (np. Ja-z-Ktos)"
    Write-Host "    -Contact    imie lub numer rozmowcy"
    Write-Host "    -Help       ta pomoc"
    Write-Host "`n  Uruchamia:"
    Write-Host "    - Serwer LLM (server.py) na localhost:8000"
    Write-Host "    - Bridge WhatsApp (bridge.js) z QR do zeskanowania"
    Write-Host ""
    return
}

# --- 1. lista modeli z Ollamy ---
Step "Wyszukiwanie wytrenowanych modeli"

$list = ollama list 2>&1 | Out-String
$models = @()
foreach ($line in ($list -split "`n")) {
    $parts = $line.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    if ($parts.Count -gt 0 -and $parts[0] -match "^\S+-z-\S+") {
        $models += $parts[0]
    }
}

if ($models.Count -eq 0) {
    Write-Host "`n[!] Brak wytrenowanych modeli. Uruchom najpierw:" -ForegroundColor Red
    Write-Host "    .\train.ps1" -ForegroundColor Yellow
    exit 1
}

if ($Model) {
    $found = $false
    foreach ($m in $models) { if ($m -eq $Model) { $found = $true; break } }
    if (!$found) {
        Write-Host "[!] Model '$Model' nie znaleziony. Dostepne: $($models -join ', ')" -ForegroundColor Red
        exit 1
    }
} elseif ($models.Count -eq 1) {
    $Model = $models[0]
    Write-Host "  Znaleziono model: $Model" -ForegroundColor Green
} else {
    Write-Host "`n  Wybierz model:" -ForegroundColor Yellow
    for ($i = 0; $i -lt $models.Count; $i++) {
        Write-Host "  $i) $($models[$i])"
    }
    $sel = Read-Host "Wybor (numer)"
    $Model = $models[[int]$sel]
}

# --- 2. konfiguracja ---
Step "Konfiguracja"

$config = Get-Content config.json -Raw -Encoding UTF8 | ConvertFrom-Json
$config.ollama_model = $Model
$personaName = ($Model -split '-z-')[0]
$config.persona_name = $personaName

if ($Contact) {
    $config.target_contact = $Contact
} elseif ([string]::IsNullOrEmpty($config.target_contact)) {
    $config.target_contact = Read-Host "Podaj imie lub numer rozmowcy (Enter by pominac)"
}

if ([string]::IsNullOrEmpty($config.ntfy_topic)) {
    $topic = Read-Host "Temat ntfy.sh na powiadomienia (Enter by pominac)"
    if ($topic) { $config.ntfy_topic = $topic }
}

$config | ConvertTo-Json | Set-Content config.json -Encoding UTF8

# detect local trained model
$modelDir = "models\$Model"
if (Test-Path "$modelDir\base_model.txt") {
    $config.model_path = (Resolve-Path $modelDir).Path
    $config | ConvertTo-Json | Set-Content config.json -Encoding UTF8
    Ok "Detected local model: $modelDir"
}

Ok "config.json zaktualizowany"

# --- 3. uruchom ---
Step "Uruchamianie"

$root = $ScriptDir
$serverJob = Start-Job -ScriptBlock {
    param($dir)
    Set-Location $dir
    python src/server.py
} -ArgumentList $root

Write-Host "  [*] Serwer LLM uruchomiony (PID: $($serverJob.Id))" -ForegroundColor Yellow
Start-Sleep 2

try {
    $health = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 5
    Ok "Serwer odpowiada na localhost:8000"
} catch {
    Write-Host "  [!] Serwer nie odpowiada. Sprawdz czy nie ma bledu." -ForegroundColor Red
}

Write-Host "`n  Otwieram WhatsApp Bridge - zeskanuj QR kodem telefonu.`n" -ForegroundColor Yellow

npm start

# cleanup
Write-Host "`n  Zatrzymywanie serwera..." -ForegroundColor Yellow
$serverJob | Stop-Job -PassThru | Remove-Job
Ok "Serwer zatrzymany"
