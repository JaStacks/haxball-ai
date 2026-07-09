#Requires -Version 5.1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$Volume = "haxball-ai-checkpoints"
$LocalDir = "recordings"

if (-not (Test-Path $LocalDir)) {
    Write-Host "No recordings/ folder - play with RECORD_LIVE=1 first."
    exit 1
}

$files = Get-ChildItem $LocalDir -Filter "*.jsonl"
if ($files.Count -eq 0) {
    Write-Host "No .jsonl files in recordings/"
    exit 1
}

Write-Host "Uploading $($files.Count) recording(s) to Modal volume $Volume ..."
foreach ($f in $files) {
    $remote = "recordings/$($f.Name)"
    # Snapshot copy avoids hash mismatch if bridge is still appending to the file
    $snapshot = Join-Path $env:TEMP "haxball-upload-$($f.Name)"
    Copy-Item $f.FullName $snapshot -Force
    Write-Host "  $($f.Name) -> $remote"
    python -m modal volume put --force $Volume $snapshot $remote
    Remove-Item $snapshot -ErrorAction SilentlyContinue
}

Write-Host "Done. Next (uploads again automatically - skip a second push_recordings):"
Write-Host "  .\scripts\train.ps1 -FineTune -Shaped -Deploy"
