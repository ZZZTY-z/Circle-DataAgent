$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "Starting DataAgent backend on http://127.0.0.1:8787 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$root\backend'; `$env:PYTHONIOENCODING='utf-8'; uv run python -m dataagent.sidecar"
) | Out-Null

Start-Sleep -Seconds 2
Set-Location "$root\desktop"
npm run dev
