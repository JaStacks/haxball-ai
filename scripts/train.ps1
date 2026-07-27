#Requires -Version 5.1
<#
.SYNOPSIS
  Unified training entry point (local, Modal, or live fine-tune).

.EXAMPLE
  .\scripts\train.ps1                      # Modal self-play (600 iters)
  .\scripts\train.ps1 -Local               # local self-play
  .\scripts\train.ps1 -FineTune -Shaped -Deploy  # uploads recordings, BC fine-tune, pull+export
  .\scripts\train.ps1 -FineTune -Deploy          # same without -Shaped (wins-only)
  .\scripts\push_recordings.ps1                  # upload only (optional; -FineTune does this)
#>
param(
    [switch]$Local,
    [switch]$FineTune,
    [switch]$Shaped,
    [switch]$AllGames,
    [int]$Iters = 0,
    [int]$Epochs = 5,
    [float]$Blend = 0.15,
    [switch]$NoResume,
    [switch]$Pull,
    [switch]$Deploy,
    [switch]$Run
)

. "$PSScriptRoot\_common.ps1"
Set-ProjectRoot

if ($Deploy) {
    $Pull = $true
}

$modeCount = @($Local, $FineTune) | Where-Object { $_ } | Measure-Object | Select-Object -ExpandProperty Count
if ($modeCount -gt 1) {
    Write-Host "Use only one of -Local or -FineTune."
    exit 1
}

if ($Local) {
    $iterArg = if ($Iters -gt 0) { $Iters } else { 600 }
    Write-Host "Local PPO self-play ($iterArg iterations)..."
    python training/train_local.py --iters $iterArg
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($Pull -or $Run) {
        Export-Policy
        if ($Run) { Start-Bridge }
    }
    exit 0
}

if ($FineTune) {
    Write-Host "Uploading recordings to Modal..."
    & "$PSScriptRoot\push_recordings.ps1"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $args = @("training/train_modal.py", "--fine-tune", "--epochs", $Epochs, "--blend", $Blend)
    if ($Shaped) { $args += "--shaped" }
    if ($AllGames) { $args += "--all-games" }
    Write-Host "Fine-tuning on Modal..."
    python -m modal run @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($Pull -or $Deploy) {
        & "$PSScriptRoot\pull_checkpoint.ps1" -Export
        if ($Run) { Start-Bridge } else {
            Write-Host "Sync complete. Play when ready: npm run bridge"
        }
    } else {
        Write-Host "Done. Sync with: npm run deploy"
    }
    exit 0
}

# Default: Modal self-play
$iterArg = if ($Iters -gt 0) { $Iters } else { 0 }
$modalArgs = @("training/train_modal.py")
if ($iterArg -gt 0) { $modalArgs += @("--iters", $iterArg) }
if ($NoResume) { $modalArgs += @("--no-resume") }

Write-Host "Training on Modal..."
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
python -m modal run @modalArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Pull -or $Deploy -or $Run) {
    & "$PSScriptRoot\pull_checkpoint.ps1" -Export
    if ($Run) { Start-Bridge } else {
        Write-Host "Sync complete. Play when ready: npm run bridge"
    }
} else {
    Write-Host "Done. Sync with: npm run deploy"
}
