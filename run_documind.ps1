$ErrorActionPreference = "Stop"

Write-Host "Starting DocuMind AI setup..." -ForegroundColor Cyan

$venvDir = Join-Path $PSScriptRoot "venv"
$venvActivate = Join-Path $venvDir "Scripts\Activate.ps1"

if (-not (Test-Path $venvActivate)) {
    Write-Host "Creating the Python virtual environment..."
    python -m venv $venvDir
}
. $venvActivate

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama is not installed. Install it first from https://ollama.com/download/windows" -ForegroundColor Yellow
    exit 1
}

$modelName = "qwen3:1.7b"
$installedModels = ollama list 2>$null | Out-String
if ($installedModels -notmatch [regex]::Escape($modelName)) {
    Write-Host "Downloading the local AI model ($modelName). This is a one-time download..." -ForegroundColor Cyan
    ollama pull $modelName
}

Write-Host "Checking Python dependencies..." -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")

Write-Host "Launching DocuMind AI..." -ForegroundColor Green
python -m streamlit run (Join-Path $PSScriptRoot "app.py")
