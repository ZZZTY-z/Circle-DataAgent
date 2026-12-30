$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot "write-build-info.ps1")
if ($LASTEXITCODE -ne 0) { throw "Build info generation failed" }
Set-Location "$root\backend"

Write-Host "Installing PyInstaller ..." -ForegroundColor Cyan
uv pip install pyinstaller
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller installation failed ($LASTEXITCODE)"
}

Write-Host "Building the Python sidecar (one-folder) ..." -ForegroundColor Cyan
uv run pyinstaller `
    --noconfirm `
    --clean `
    --windowed `
    --name dataagent-sidecar `
    --paths . `
    --collect-submodules dataagent `
    --collect-submodules uvicorn `
    --collect-all sklearn `
    --collect-all scipy `
    --collect-all statsmodels `
    --collect-all plotly `
    --collect-all polars `
    --collect-all duckdb `
    --collect-all langgraph `
    --collect-all langchain_core `
    --collect-all langchain_openai `
    --collect-submodules pyarrow `
    --collect-submodules sqlalchemy.dialects `
    --hidden-import openpyxl `
    --hidden-import pymysql `
    --hidden-import psycopg `
    --add-data "$root\backend\dataagent\build_info.json;dataagent" `
    --exclude-module sklearn.tests `
    --exclude-module scipy.tests `
    --exclude-module statsmodels.tests `
    --exclude-module pandas.tests `
    --exclude-module numpy.tests `
    --exclude-module matplotlib `
    --exclude-module tkinter `
    launcher.py
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller sidecar build failed ($LASTEXITCODE)"
}

$sidecar = Join-Path $root "backend\dist\dataagent-sidecar\dataagent-sidecar.exe"
if (-not (Test-Path -LiteralPath $sidecar)) {
    throw "Expected sidecar executable was not produced: $sidecar"
}

Write-Host ""
Write-Host "Built: backend\dist\dataagent-sidecar\dataagent-sidecar.exe" -ForegroundColor Green
Write-Host "Next: cd desktop; npm run dist" -ForegroundColor Green
