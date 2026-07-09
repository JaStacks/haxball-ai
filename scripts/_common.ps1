# Shared helpers for haxball-ai scripts
$ErrorActionPreference = "Stop"

function Set-ProjectRoot {
    Set-Location $PSScriptRoot\..
}

function Ensure-CheckpointsDir {
    New-Item -ItemType Directory -Force -Path "checkpoints" | Out-Null
}

function Export-Policy {
    Write-Host "Exporting checkpoint -> runtime/policy.json ..."
    python -m export.export_policy
    if (-not (Test-Path "runtime\policy.json")) {
        throw "Export failed - runtime/policy.json was not created."
    }
}

function Test-EnvReady {
    if (-not (Test-Path ".env")) {
        Write-Host "Missing .env - copy .env.example and set HEADLESS_TOKEN"
        return $false
    }
    $token = (Get-Content ".env" | Where-Object { $_ -match '^\s*HEADLESS_TOKEN=(.+)$' } | ForEach-Object {
        if ($_ -match '^\s*HEADLESS_TOKEN=(.+)$') { $Matches[1].Trim() }
    } | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($token)) {
        Write-Host "HEADLESS_TOKEN is empty in .env - get one at https://www.haxball.com/headlesstoken"
        return $false
    }
    return $true
}

function Start-Bridge {
    if (-not (Test-EnvReady)) { exit 1 }
    Write-Host "Starting bridge (host + player + policy)..."
    npm run bridge
}
