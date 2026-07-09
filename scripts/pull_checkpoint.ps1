#Requires -Version 5.1
<#
.SYNOPSIS
  Pull latest checkpoint from Modal volume.

.EXAMPLE
  .\scripts\pull_checkpoint.ps1
  .\scripts\pull_checkpoint.ps1 -Export    # also export runtime/policy.json
#>
param(
    [switch]$Export
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

# Modal CLI prints Unicode (e.g. checkmarks); avoid charmap errors on Windows.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$Volume = "haxball-ai-checkpoints"
$Remote = "latest/model.pt"
$Local = "checkpoints\model.pt"

New-Item -ItemType Directory -Force -Path "checkpoints" | Out-Null

Write-Host "Pulling $Volume/$Remote ..."
python -m modal volume get --force $Volume $Remote $Local
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path "checkpoints\meta.json") { Remove-Item "checkpoints\meta.json" -ErrorAction SilentlyContinue }
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
python -m modal volume get --force $Volume "latest/meta.json" "checkpoints\meta.json" 2>&1 | Out-Null
$metaOk = ($LASTEXITCODE -eq 0) -and (Test-Path "checkpoints\meta.json")
$ErrorActionPreference = $prevErr
if (-not $metaOk) {
    Write-Host "Note: latest/meta.json not on volume (export will infer metadata from checkpoint)."
}

Write-Host "Saved to $Local"

if ($Export) {
    . "$PSScriptRoot\_common.ps1"
    Export-Policy
}
