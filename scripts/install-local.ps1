param(
    [string]$ZipPath = '',
    [string]$AppDir = '',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $repo
if (-not $AppDir) {
    if ($env:DATAAGENT_APP_DIR) { $AppDir = $env:DATAAGENT_APP_DIR }
    else { $AppDir = Join-Path $projectRoot 'app' }
}
$appDir = [System.IO.Path]::GetFullPath($AppDir)
$releasesDir = Join-Path $projectRoot 'releases'
$backupsDir = Join-Path $projectRoot 'backups'
New-Item -ItemType Directory -Force -Path $releasesDir, $backupsDir | Out-Null

if (-not $ZipPath) {
    $latest = Get-ChildItem -LiteralPath $releasesDir -Filter 'DataAgent-*-portable-win-x64.zip' -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $latest) { throw "No release ZIP found in $releasesDir" }
    $ZipPath = $latest.FullName
}
$zip = (Resolve-Path -LiteralPath $ZipPath).Path
if (-not (Test-Path -LiteralPath $zip)) { throw "ZIP not found: $zip" }

# Verify checksum alongside the ZIP when present.
$shaFile = [System.IO.Path]::ChangeExtension($zip, '.sha256')
if (Test-Path -LiteralPath $shaFile) {
    $expectedHash = ((Get-Content -LiteralPath $shaFile -Raw).Trim() -split '\s+')[0]
    $actualHash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($expectedHash -ne $actualHash) { throw "SHA-256 mismatch for $zip" }
}

Get-Process DataAgent, dataagent-sidecar -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500

$stage = Join-Path $projectRoot ("app.staging-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
$verifyHome = Join-Path $backupsDir ("_install_home-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $verifyHome | Out-Null
$sidecarProc = $null
try {
    Expand-Archive -LiteralPath $zip -DestinationPath $stage -Force
    $exe = Join-Path $stage 'DataAgent.exe'
    $infoPath = Join-Path $stage 'resources\build-info.json'
    if (-not (Test-Path -LiteralPath $exe)) { throw 'ZIP missing DataAgent.exe' }
    if (-not (Test-Path -LiteralPath $infoPath)) { throw 'ZIP missing resources/build-info.json' }
    $newInfo = Get-Content -LiteralPath $infoPath -Raw | ConvertFrom-Json
    if ($zip -notmatch [regex]::Escape("DataAgent-$($newInfo.version)-portable-win-x64.zip")) {
        throw "ZIP name/version mismatch: $zip vs $($newInfo.version)"
    }

    # Smoke-test the bundled sidecar from staging before touching the official app.
    $port = Get-Random -Minimum 8780 -Maximum 8890
    $env:DATAAGENT_HOME = $verifyHome
    $env:DATAAGENT_PORT = [string]$port
    $env:DATAAGENT_TOKEN = 'install-check'
    $env:DATAAGENT_PACKAGED = '1'
    $sidecarProc = Start-Process -FilePath (Join-Path $stage 'resources\backend\dataagent-sidecar.exe') -PassThru -WindowStyle Hidden
    $health = $null
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $candidate = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/health" -TimeoutSec 2
            if ($candidate.status -eq 'ok') { $health = $candidate; break }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    if (-not $health -or $health.version -ne $newInfo.version -or $health.build_id -ne $newInfo.build_id) {
        throw "Staged sidecar health/build-id check failed: $($health | ConvertTo-Json -Compress)"
    }
    if ($sidecarProc -and -not $sidecarProc.HasExited) { Stop-Process -Id $sidecarProc.Id -Force -ErrorAction SilentlyContinue }
    $sidecarProc = $null
    Remove-Item Env:DATAAGENT_PORT, Env:DATAAGENT_TOKEN, Env:DATAAGENT_PACKAGED -ErrorAction SilentlyContinue

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $oldVersion = 'none'
    $oldBuild = 'none'
    $backupPath = ''
    if (Test-Path -LiteralPath $appDir) {
        $oldInfoPath = Join-Path $appDir 'resources\build-info.json'
        if (Test-Path -LiteralPath $oldInfoPath) {
            $oldInfo = Get-Content -LiteralPath $oldInfoPath -Raw | ConvertFrom-Json
            $oldVersion = [string]$oldInfo.version
            $oldBuild = [string]$oldInfo.build_id
        } else {
            $oldVersion = '0.1.1'
            try { $oldVersion = (Get-Item -LiteralPath (Join-Path $appDir 'DataAgent.exe')).VersionInfo.ProductVersion } catch { }
        }
        $shortOld = ($oldBuild -replace '[^A-Za-z0-9._+-]', '_')
        if ($shortOld.Length -gt 60) { $shortOld = $shortOld.Substring(0, 60) }
        $backupPath = Join-Path $backupsDir ("app-$oldVersion-$shortOld-$stamp")
        Move-Item -LiteralPath $appDir -Destination $backupPath
        Write-Host "Backed up old app ($oldVersion) -> $backupPath"
    }
    try {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $appDir) | Out-Null
        Move-Item -LiteralPath $stage -Destination $appDir
        $stage = ''
    } catch {
        if ($backupPath -and -not (Test-Path -LiteralPath $appDir) -and (Test-Path -LiteralPath $backupPath)) {
            Move-Item -LiteralPath $backupPath -Destination $appDir
        }
        throw
    }

    # Update desktop shortcut to the official app directory (never dev/build dirs).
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
    $legacy = Join-Path $desktop 'DataAgent.lnk'
    if (Test-Path -LiteralPath $legacy) { Remove-Item -LiteralPath $legacy -Force -ErrorAction SilentlyContinue }
    # Desktop should only keep the single shortcut; release packages live in releases/.
    Get-ChildItem -LiteralPath $desktop -Filter 'DataAgent-*.zip' -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

    $record = [ordered]@{
        installed_at = (Get-Date).ToString('o')
        version = $newInfo.version
        build_id = $newInfo.build_id
        source_fingerprint = $newInfo.source_fingerprint
        zip = $zip
        sha256 = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
        app_dir = $appDir
        shortcut = $lnkPath
        target = $sc.TargetPath
        working_directory = $sc.WorkingDirectory
        backup = $backupPath
        previous_version = $oldVersion
    }
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $releasesDir 'installed.json') -Encoding utf8

    # Keep the three newest app backups, remove older ones only.
    $oldBackups = Get-ChildItem -LiteralPath $backupsDir -Directory -Filter 'app-*' | Sort-Object LastWriteTime -Descending | Select-Object -Skip 3
    foreach ($b in $oldBackups) { Remove-Item -LiteralPath $b.FullName -Recurse -Force -ErrorAction SilentlyContinue }

    Write-Host "INSTALL_OK version=$($newInfo.version) build_id=$($newInfo.build_id) backup=$backupPath"
} finally {
    if ($sidecarProc -and -not $sidecarProc.HasExited) { Stop-Process -Id $sidecarProc.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item Env:DATAAGENT_HOME, Env:DATAAGENT_PORT, Env:DATAAGENT_TOKEN, Env:DATAAGENT_PACKAGED -ErrorAction SilentlyContinue
    if ($stage -and (Test-Path -LiteralPath $stage)) { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $verifyHome) { Remove-Item -LiteralPath $verifyHome -Recurse -Force -ErrorAction SilentlyContinue }
}
