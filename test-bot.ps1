param(
    [string]$ChatFile,
    [string]$Model,
    [int]$Turns = 0,
    [switch]$Realtime,
    [int]$MaxDelay = 300,
    [int]$BurstGap = 120,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

function Step($s) { Write-Host "`n==============================`n  $s`n==============================" -ForegroundColor Cyan }

if ($Help) {
    Write-Host @"

  test-bot.ps1 - testuje model na historii WhatsApp

  Uzycie:
    .\test-bot.ps1                                    # interaktywnie
    .\test-bot.ps1 -ChatFile chat.txt                 # + wybor modelu
    .\test-bot.ps1 -ChatFile chat.txt -Model "Ja-z-Ktos" -Turns 20  # szybko
    .\test-bot.ps1 -ChatFile chat.txt -Model "Ja-z-Ktos" -Realtime   # z oryginalnymi opoznieniami

  Parametry:
    -ChatFile   sciezka do exportu WhatsApp (.txt)
    -Model      nazwa wytrenowanego modelu (np. Ja-z-Ktos)
    -Turns      liczba tur (0 = wszystkie)
    -Realtime   symuluj rzeczywiste opoznienia miedzy wiadomosciami
    -MaxDelay   max opoznienie w sekundach (dom. 300 = 5 min)
    -BurstGap   przerwa zamykajaca serie (dom. 120 = 2 min)
    -Help       ta pomoc

  Wynik: generuje test.html i otwiera w przegladarce

"@
    return
}

# --- 1. plik exportu ---
if (!$ChatFile) {
    $lookup = @(Get-ChildItem -Path exports -Filter "*.txt" -ErrorAction SilentlyContinue)
    if ($lookup.Count -eq 0) { $lookup = @(Get-ChildItem -Filter "*.txt" | Where-Object { $_.Name -ne "requirements.txt" }) }
    if ($lookup.Count -eq 0) {
        $ChatFile = Read-Host "Podaj sciezke do exportu WhatsApp (.txt)"
    } elseif ($lookup.Count -eq 1) {
        $ChatFile = $lookup[0].FullName
        Write-Host "  Plik: $ChatFile" -ForegroundColor Yellow
    } else {
        Write-Host "`n  Wybierz plik:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $lookup.Count; $i++) {
            Write-Host "  $i) $($lookup[$i].Name)"
        }
        $sel = Read-Host "Wybor (numer)"
        $ChatFile = $lookup[[int]$sel].FullName
    }
}

if (!(Test-Path $ChatFile)) { Write-Host "[!] Plik nie istnieje: $ChatFile" -ForegroundColor Red; exit 1 }

# --- 2. lista modeli ---
Step "Wyszukiwanie wytrenowanych modeli"

$list = ollama list 2>&1 | Out-String
$models = @()
foreach ($line in ($list -split "`n")) {
    if ($line -match '^\S+-z-\S+') {
        $models += $line.Split()[0]
    }
}

if ($models.Count -eq 0) {
    Write-Host "`n[!] Brak wytrenowanych modeli. Uruchom najpierw:" -ForegroundColor Red
    Write-Host "    .\train.ps1" -ForegroundColor Yellow
    exit 1
}

if ($Model) {
    if ($models -notcontains $Model) {
        Write-Host "[!] Model '$Model' nie znaleziony. Dostepne: $($models -join ', ')" -ForegroundColor Red
        exit 1
    }
} elseif ($models.Count -eq 1) {
    $Model = $models[0]
    Write-Host "  Model: $Model" -ForegroundColor Green
} else {
    Write-Host "`n  Wybierz model:" -ForegroundColor Yellow
    for ($i = 0; $i -lt $models.Count; $i++) {
        Write-Host "  $i) $($models[$i])"
    }
    $sel = Read-Host "Wybor (numer)"
    $Model = $models[[int]$sel]
}

# --- 3. wyciagnij personÄ™ i interlokutora z nazwy modelu ---
$parts = $Model -split '-z-'
$personaName = $parts[0]
$interlocutorName = $parts[1]

# --- 4. uruchom test ---
Step "Testowanie modelu '$Model' na $ChatFile"

$htmlFile = "test-$Model.html"
$turnsArg = if ($Turns -gt 0) { "--turns $Turns" } else { "" }
$realArg = if ($Realtime) { "--real-time --max-delay $MaxDelay --burst-gap $BurstGap" } else { "" }

python src/test_bot.py $ChatFile `
    --persona $personaName `
    --interlocutor $interlocutorName `
    --model $Model `
    $turnsArg `
    $realArg `
    --html $htmlFile

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n  [+] Wynik: $htmlFile" -ForegroundColor Green
    Start-Process $htmlFile
}

