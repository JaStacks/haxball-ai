# Start Go tick store (SQLite WAL, WS ingest on :9000)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Go = if ($env:GOEXE) { $env:GOEXE } elseif (Test-Path "$env:ProgramFiles\Go\bin\go.exe") { "$env:ProgramFiles\Go\bin\go.exe" } else { "go" }
Set-Location (Join-Path $Root "go")
& $Go run ./tickstore serve --addr :9000 --db (Join-Path $Root "data\ticks.db")
