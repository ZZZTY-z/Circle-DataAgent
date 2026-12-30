param(
    [Parameter(Mandatory = $true)][string]$ZipPath,
    [switch]$SkipGuiSmoke
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $root
$zip = (Resolve-Path -LiteralPath $ZipPath).Path
if (-not (Test-Path -LiteralPath $zip)) { throw "ZIP not found: $zip" }
$stageRoot = Join-Path $projectRoot 'backups\_verify'
New-Item -ItemType Directory -Force -Path $stageRoot | Out-Null
$stage = Join-Path $stageRoot ("stage-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
$homeDir = Join-Path $stageRoot ("home-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $homeDir | Out-Null
$sidecarProc = $null
$guiProc = $null
$checks = New-Object System.Collections.Generic.List[object]
function Add-Check([string]$name, [bool]$ok, $detail = '') {
    $checks.Add([pscustomobject]@{ name = $name; ok = $ok; detail = $detail })
    if ($ok) { Write-Host "PASS $name" -ForegroundColor Green } else { Write-Host "FAIL $name :: $detail" -ForegroundColor Red }
}
try {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $names = @($archive.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
        foreach ($required in @('DataAgent.exe', 'resources/app.asar', 'resources/icon.ico', 'resources/build-info.json', 'resources/backend/dataagent-sidecar.exe')) {
            Add-Check "zip-entry $required" ($names -contains $required)
        }
        Add-Check 'zip does not contain dev node_modules' (-not ($names | Where-Object { $_ -like 'resources/app.asar.unpacked/node_modules/*' } | Select-Object -First 1))
    } finally { $archive.Dispose() }

    Expand-Archive -LiteralPath $zip -DestinationPath $stage -Force
    Add-Check 'extracted DataAgent.exe' (Test-Path -LiteralPath (Join-Path $stage 'DataAgent.exe'))
    $buildInfoPath = Join-Path $stage 'resources\build-info.json'
    if (-not (Test-Path -LiteralPath $buildInfoPath)) { throw 'resources/build-info.json missing after extraction' }
    $info = Get-Content -LiteralPath $buildInfoPath -Raw | ConvertFrom-Json
    $pkg = Get-Content -LiteralPath (Join-Path $root 'desktop\package.json') -Raw | ConvertFrom-Json
    Add-Check 'zip filename version matches package.json' ($zip -match [regex]::Escape("DataAgent-$($pkg.version)-portable-win-x64.zip"))
    Add-Check 'build-info version matches package.json' ($info.version -eq [string]$pkg.version) "$($info.version) vs $($pkg.version)"
    Add-Check 'build-info has build_id/fingerprint' ([bool]$info.build_id -and [string]$info.build_id -ne 'dev')
    $expectedFp = if ($info.source_fingerprint) { [string]$info.source_fingerprint } else { '' }

    # Bundled sidecar health check on an isolated home.
    $port = Get-Random -Minimum 8780 -Maximum 8890
    $env:DATAAGENT_HOME = $homeDir
    $env:DATAAGENT_PORT = [string]$port
    $env:DATAAGENT_TOKEN = 'verify'
    $env:DATAAGENT_PACKAGED = '1'
    $sidecarExe = Join-Path $stage 'resources\backend\dataagent-sidecar.exe'
    $sidecarProc = Start-Process -FilePath $sidecarExe -PassThru -WindowStyle Hidden
    $health = $null
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/health" -TimeoutSec 2
            if ($health.status -eq 'ok') { break }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    Add-Check 'bundled sidecar health' ($null -ne $health -and $health.status -eq 'ok') $health
    if ($health) {
        Add-Check 'sidecar version matches build-info' ($health.version -eq $info.version) "$($health.version) vs $($info.version)"
        Add-Check 'sidecar build_id matches build-info' ($health.build_id -eq $info.build_id) "$($health.build_id) vs $($info.build_id)"
        if ($expectedFp) { Add-Check 'sidecar source_fingerprint matches' ($health.source_fingerprint -eq $expectedFp) }
        $tools = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/tools" -Headers @{ 'X-DataAgent-Token' = 'verify' } -TimeoutSec 15
        $toolNames = @($tools.tools | ForEach-Object { $_.name })
        Add-Check 'tools include filter_rows/export_dataset/join_datasets' (($toolNames -contains 'filter_rows') -and ($toolNames -contains 'export_dataset') -and ($toolNames -contains 'join_datasets')) "count=$($tools.count)"
    }
    if ($sidecarProc -and -not $sidecarProc.HasExited) { Stop-Process -Id $sidecarProc.Id -Force -ErrorAction SilentlyContinue }
    $sidecarProc = $null
    Remove-Item Env:DATAAGENT_PORT, Env:DATAAGENT_TOKEN, Env:DATAAGENT_PACKAGED -ErrorAction SilentlyContinue

    if (-not $SkipGuiSmoke) {
        $guiHome = Join-Path $stageRoot ("guihome-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
        New-Item -ItemType Directory -Force -Path $guiHome | Out-Null
        $env:DATAAGENT_HOME = $guiHome
        $guiProc = Start-Process -FilePath (Join-Path $stage 'DataAgent.exe') -WorkingDirectory $stage -PassThru
        $guiHealth = $null
        for ($i = 0; $i -lt 40; $i++) {
            if ($guiProc.HasExited) { break }
            $listeners = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.OwningProcess -eq (Get-Process -Name dataagent-sidecar -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id) }
            foreach ($l in $listeners) {
                try {
                    $candidate = Invoke-RestMethod -Uri "http://127.0.0.1:$($l.LocalPort)/api/health" -TimeoutSec 2
                    if ($candidate.status -eq 'ok') { $guiHealth = $candidate; break }
                } catch { }
            }
            if ($guiHealth) { break }
            Start-Sleep -Milliseconds 500
        }
        Add-Check 'normal GUI launch (no sandbox flags) health' ($null -ne $guiHealth) "exit=$($guiProc.ExitCode)"
        if ($guiHealth) {
            Add-Check 'GUI sidecar version/build match' ($guiHealth.version -eq $info.version -and $guiHealth.build_id -eq $info.build_id)
        }
    }
} finally {
    if ($sidecarProc -and -not $sidecarProc.HasExited) { Stop-Process -Id $sidecarProc.Id -Force -ErrorAction SilentlyContinue }
    if ($guiProc -and -not $guiProc.HasExited) { Stop-Process -Id $guiProc.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 500
    Get-Process DataAgent, dataagent-sidecar -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Remove-Item Env:DATAAGENT_HOME, Env:DATAAGENT_PORT, Env:DATAAGENT_TOKEN, Env:DATAAGENT_PACKAGED -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $homeDir) { Remove-Item -LiteralPath $homeDir -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath (Join-Path $stageRoot 'guihome-*')) { Get-ChildItem -LiteralPath $stageRoot -Directory -Filter 'guihome-*' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue }
}
$failed = @($checks | Where-Object { -not $_.ok })
$report = [ordered]@{
    zip = $zip
    size = (Get-Item -LiteralPath $zip).Length
    sha256 = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    build_info = $info
    gui_smoke_skipped = [bool]$SkipGuiSmoke
    passed = @($checks | Where-Object { $_.ok }).Count
    total = $checks.Count
    all_passed = ($failed.Count -eq 0)
    checks = $checks
    generated_at = (Get-Date).ToString('o')
}
$reportPath = Join-Path $projectRoot 'backups\_verify\last-verify.json'
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Host "VERIFY_RESULT passed=$($report.passed)/$($report.total) all_passed=$($report.all_passed) report=$reportPath"
if ($failed.Count -gt 0) { exit 1 }
