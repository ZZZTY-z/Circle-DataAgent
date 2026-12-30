param(
    [string]$BackupPath = '',
    [string]$AppDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $repo
if (-not $AppDir) {
    if ($env:DATAAGENT_APP_DIR) { $AppDir = $env:DATAAGENT_APP_DIR }
    else { $AppDir = Join-Path $projectRoot 'app' }
}
$appDir = [System.IO.Path]::GetFullPath($AppDir)
$backupsDir = Join-Path $projectRoot 'backups'
$releasesDir = Join-Path $projectRoot 'releases'

if (-not $BackupPath) {
    $latest = Get-ChildItem -LiteralPath $backupsDir -Directory -Filter 'app-*' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $latest) { throw "No app backups found in $backupsDir" }
    $BackupPath = $latest.FullName
}
$backup = (Resolve-Path -LiteralPath $BackupPath).Path
if (-not (Test-Path -LiteralPath (Join-Path $backup 'DataAgent.exe'))) { throw "Invalid backup (missing DataAgent.exe): $backup" }

Get-Process DataAgent, dataagent-sidecar -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$failedPath = ''
if (Test-Path -LiteralPath $appDir) {
    $failedPath = Join-Path $backupsDir "app-failed-$stamp"
    Move-Item -LiteralPath $appDir -Destination $failedPath
}
try {
    Move-Item -LiteralPath $backup -Destination $appDir
} catch {
    if ($failedPath -and -not (Test-Path -LiteralPath $appDir) -and (Test-Path -LiteralPath $failedPath)) {
        Move-Item -LiteralPath $failedPath -Destination $appDir
    }
    throw
}

$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop 'Circle-DataAgent.lnk'
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut($lnkPath)
$sc.TargetPath = Join-Path $appDir 'DataAgent.exe'
$sc.WorkingDirectory = $appDir
$sc.Arguments = ''
$icon = Join-Path $appDir 'resources\icon.ico'
$sc.IconLocation = if (Test-Path -LiteralPath $icon) { "$icon,0" } else { (Join-Path $appDir 'DataAgent.exe') + ',0' }
$sc.Description = 'Circle DataAgent'
$sc.Save()

$infoPath = Join-Path $appDir 'resources\build-info.json'
$version = ''
$buildId = ''
if (Test-Path -LiteralPath $infoPath) {
    $info = Get-Content -LiteralPath $infoPath -Raw | ConvertFrom-Json
    $version = [string]$info.version
    $buildId = [string]$info.build_id
}
$record = [ordered]@{
    rolled_back_at = (Get-Date).ToString('o')
    restored_from_backup = $backup
    failed_app_moved_to = $failedPath
    version = $version
    build_id = $buildId
    app_dir = $appDir
    shortcut = $lnkPath
    target = $sc.TargetPath
}
New-Item -ItemType Directory -Force -Path $releasesDir | Out-Null
$record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $releasesDir 'installed.json') -Encoding utf8
Write-Host "ROLLBACK_OK version=$version build_id=$buildId backup=$backup moved_failed_to=$failedPath"
