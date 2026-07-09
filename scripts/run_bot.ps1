#Requires -Version 5.1
<#
.SYNOPSIS
  Run the bridge (export policy from local checkpoint if needed).

  Prefer .\scripts\deploy.ps1 to pull from Modal first.
#>
param(
    [switch]$Pull
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\_common.ps1"
Set-ProjectRoot

if ($Pull) {
    & "$PSScriptRoot\pull_checkpoint.ps1" -Export
} elseif (-not (Test-Path "runtime\policy.json")) {
    if (Test-Path "checkpoints\model.pt") {
        Export-Policy
    } else {
        Write-Host "No runtime/policy.json or checkpoints\model.pt - run .\scripts\deploy.ps1"
        exit 1
    }
}

Start-Bridge
