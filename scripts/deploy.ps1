#Requires -Version 5.1
<#
.SYNOPSIS
  Pull latest checkpoint from Modal and export policy.json.

.EXAMPLE
  .\scripts\deploy.ps1           # pull + export (default)
  .\scripts\deploy.ps1 -Run      # pull + export + start bridge
  .\scripts\deploy.ps1 -Local    # export local checkpoint only
#>
param(
    [switch]$Run,
    [switch]$Local
)

. "$PSScriptRoot\_common.ps1"
Set-ProjectRoot

if (-not $Local) {
    & "$PSScriptRoot\pull_checkpoint.ps1" -Export
} else {
    if (-not (Test-Path "checkpoints\model.pt")) {
        Write-Host "No checkpoints\model.pt - train locally or pull from Modal first."
        exit 1
    }
    Export-Policy
}

if ($Run) {
    Start-Bridge
} else {
    Write-Host "Sync complete. Play when ready: npm run bridge"
}
