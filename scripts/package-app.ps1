param(
    [switch]$Dir,
    [switch]$Installer
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ($Dir -and $Installer) {
    throw "Choose either -Dir or -Installer, not both."
}
& (Join-Path $PSScriptRoot "write-build-info.ps1") -IfMissing
if ($LASTEXITCODE -ne 0) { throw "Build info generation failed" }

# Avoid signing and use domestic mirrors for the Electron / NSIS downloads.
$env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
$env:ELECTRON_MIRROR = "https://npmmirror.com/mirrors/electron/"
$env:ELECTRON_BUILDER_BINARIES_MIRROR = "https://npmmirror.com/mirrors/electron-builder-binaries/"

Set-Location "$root\desktop"

if ($Dir) {
    Write-Host "Building unpacked app (release\win-unpacked) ..." -ForegroundColor Cyan
    npx electron-builder --dir
    if ($LASTEXITCODE -ne 0) { throw "Unpacked app build failed ($LASTEXITCODE)" }
} elseif ($Installer) {
    Write-Host "Building Windows installer (release\*.exe) ..." -ForegroundColor Cyan
    npx electron-builder
    if ($LASTEXITCODE -ne 0) { throw "Windows installer build failed ($LASTEXITCODE)" }
} else {
    Write-Host "Building portable app folder ..." -ForegroundColor Cyan
    npx electron-builder --dir
    if ($LASTEXITCODE -ne 0) { throw "Portable app build failed ($LASTEXITCODE)" }

    # Refuse to ship a package whose desktop build identity does not match
    # the sidecar build actually bundled under resources\backend.
    $expectedInfo = Get-Content (Join-Path $root "desktop\build\build-info.json") -Raw | ConvertFrom-Json
    $packagedDesktopInfo = Join-Path $root "desktop\release\win-unpacked\resources\build-info.json"
    if (-not (Test-Path -LiteralPath $packagedDesktopInfo)) { throw "Packaged build-info.json is missing" }
    $desktopInfo = Get-Content -LiteralPath $packagedDesktopInfo -Raw | ConvertFrom-Json
    $sidecarInfoCandidates = @(
        (Join-Path $root "desktop\release\win-unpacked\resources\backend\_internal\dataagent\build_info.json"),
        (Join-Path $root "desktop\release\win-unpacked\resources\backend\dataagent\build_info.json")
    )
    $sidecarInfoPath = $sidecarInfoCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $sidecarInfoPath) { throw "Bundled sidecar build_info.json is missing" }
    $sidecarInfo = Get-Content -LiteralPath $sidecarInfoPath -Raw | ConvertFrom-Json
    if (
        $desktopInfo.build_id -ne $expectedInfo.build_id -or
        $sidecarInfo.build_id -ne $expectedInfo.build_id -or
        $sidecarInfo.version -ne $expectedInfo.version
    ) {
        throw "Build identity mismatch: desktop=$($desktopInfo.build_id) sidecar=$($sidecarInfo.build_id) expected=$($expectedInfo.build_id)"
    }
    Write-Host "Build identity verified: $($expectedInfo.build_id)" -ForegroundColor Green

    $package = Get-Content package.json -Raw | ConvertFrom-Json
    $archive = "release\DataAgent-$($package.version)-portable-win-x64.zip"
    if (Test-Path $archive) {
        Remove-Item -LiteralPath $archive -Force
    }

    Write-Host "Creating portable ZIP ($archive) ..." -ForegroundColor Cyan
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        (Join-Path (Get-Location) "release\win-unpacked"),
        (Join-Path (Get-Location) $archive),
        [System.IO.Compression.CompressionLevel]::Fastest,
        $false
    )
    Write-Host "Portable ZIP ready: desktop\$archive" -ForegroundColor Green
}
