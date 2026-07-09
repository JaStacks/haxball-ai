#Requires -Version 5.1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "Installing Python deps..."
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv sync --extra dev
} else {
    Write-Host "uv not found — using pip"
    python -m pip install -e ".[dev]"
}

Write-Host "Installing Node deps..."
npm install --ignore-scripts

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example — set HEADLESS_TOKEN before running bot."
}

Write-Host "Verifying imports..."
python -c "import haxball_core, haxballgym; print('haxballgym OK')"

Write-Host "Setup complete."
