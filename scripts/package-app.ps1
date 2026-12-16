param(
    [switch]$Dir,
    [switch]$Installer
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ($Dir -and $Installer) {
    throw "Choose either -Dir or -Installer, not both."
}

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
