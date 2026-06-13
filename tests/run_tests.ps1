$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $ScriptDir

function Step($s) { Write-Host "`n==============================`n  $s`n==============================" -ForegroundColor Cyan }
function Ok($s) { Write-Host "  [+] $s" -ForegroundColor Green }
function Fail($s) { Write-Host "  [!] $s" -ForegroundColor Red }

$allOk = $true

# --- 1. test: Docker ---
Step "Test 1: Docker (Linux/PS Core)"
if (Get-Command docker -ErrorAction SilentlyContinue) {
    $tmp = New-Item -ItemType Directory -Path "$env:TEMP\whatapp-docker-test" -Force
    Copy-Item "$Root\*" "$tmp\" -Recurse -Exclude @("node_modules", ".wwebjs_auth", ".wwebjs_cache")
    Set-Location $tmp
    docker build -t whatapp-test -f tests\Dockerfile.test .
    if ($LASTEXITCODE -eq 0) { Ok "Docker OK" } else { Fail "Docker FAILED"; $allOk = $false }
    Set-Location $Root
    Remove-Item $tmp -Recurse -Force
} else {
    Write-Host "  [-] Docker not available, skipping"
}

# --- 2. test: Python syntax & settings_loader ---
Step "Test 2: Python syntax & settings_loader"
Set-Location $Root
python -c "import sys; sys.path.insert(0,'src'); from settings_loader import get_settings, get_config; s=get_settings(); c=get_config(); print(f'settings: {len(s)} sections, config: {len(c)} keys')" 2>&1
if ($LASTEXITCODE -eq 0) { Ok "settings_loader OK" } else { Fail "settings_loader FAILED"; $allOk = $false }

# --- 3. test: Python unit tests ---
Step "Test 3: Python unit tests"
Set-Location $Root
python -m pytest tests/ -v --tb=short 2>&1
if ($LASTEXITCODE -eq 0) { Ok "pytest OK" } else { Fail "pytest FAILED"; $allOk = $false }

# --- 3. test: .ps1 syntax ---
Step "Test 3: PowerShell script syntax"
$scripts = @("install.ps1", "train.ps1", "test-bot.ps1", "start-bot.ps1")
foreach ($s in $scripts) {
    $p = "$Root\$s"
    if (Test-Path $p) {
        $tokens = $null; $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($p, [ref]$tokens, [ref]$errors)
        if ($errors.Count -gt 0) {
            Fail "$s - PARSE ERROR"
            foreach ($e in $errors) { Write-Host "    $($e.Message)" -ForegroundColor Red }
            $allOk = $false
        } else { Ok "$s - syntax OK" }
    } else { Fail "$s - not found" }
}

# --- 4. test: node syntax ---
Step "Test 4: Node.js syntax"
Set-Location $Root
node -c bridge.js 2>&1
if ($LASTEXITCODE -eq 0) { Ok "bridge.js - syntax OK" } else { Fail "bridge.js - FAILED"; $allOk = $false }

# --- summary ---
Write-Host "`n=============================="
if ($allOk) { Write-Host "  ALL TESTS PASSED" -ForegroundColor Green } else { Write-Host "  SOME TESTS FAILED" -ForegroundColor Red }
Write-Host "=============================="
