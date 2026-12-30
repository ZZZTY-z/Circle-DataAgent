param(
    [switch]$SkipTests,
    [switch]$SkipBuild,
    [switch]$SkipInstall,
    [switch]$SkipGuiSmoke,
    [string]$AppDir = ''
)

$ErrorActionPreference = 'Stop'
$scriptsDir = $PSScriptRoot
$repo = Split-Path -Parent $scriptsDir
$projectRoot = Split-Path -Parent $repo
$releasesDir = Join-Path $projectRoot 'releases'
New-Item -ItemType Directory -Force -Path $releasesDir | Out-Null

function Invoke-Step([string]$label, [scriptblock]$block) {
    Write-Host "== $label ==" -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE)" }
}

# 1. Version consistency check
$pkg = Get-Content -LiteralPath (Join-Path $repo 'desktop\package.json') -Raw | ConvertFrom-Json
$version = [string]$pkg.version
$buildInfoPy = Get-Content -LiteralPath (Join-Path $repo 'backend\dataagent\build_info.py') -Raw
if ($buildInfoPy -notmatch ('APP_VERSION\s*=\s*"' + [regex]::Escape($version) + '"')) {
    throw "Version mismatch: desktop/package.json=$version vs backend/dataagent/build_info.py APP_VERSION"
}
Write-Host "Version check OK: $version"

# 2. Tests (backend full + frontend typecheck/test:bi)
if (-not $SkipTests) {
    Push-Location (Join-Path $repo 'backend')
    try {
        & (Join-Path $repo 'backend\.venv\Scripts\python.exe') -m pytest -q
        if ($LASTEXITCODE -ne 0) { throw "Backend tests failed ($LASTEXITCODE)" }
    } finally { Pop-Location }
    Push-Location (Join-Path $repo 'desktop')
    try {
        & npm.cmd run typecheck
        if ($LASTEXITCODE -ne 0) { throw "Frontend typecheck failed ($LASTEXITCODE)" }
        & npm.cmd run test:bi
        if ($LASTEXITCODE -ne 0) { throw "Frontend test:bi failed ($LASTEXITCODE)" }
    } finally { Pop-Location }
}

# 3. Build sidecar + frontend + portable package (unless reusing built artifacts)
if (-not $SkipBuild) {
    Invoke-Step 'Build info + sidecar' {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scriptsDir 'build-sidecar.ps1')
    }
    Push-Location (Join-Path $repo 'desktop')
    try {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Desktop build failed ($LASTEXITCODE)" }
    } finally { Pop-Location }
    Invoke-Step 'Package portable ZIP' {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scriptsDir 'package-app.ps1')
    }
}

$zip = Join-Path $repo "desktop\release\DataAgent-$version-portable-win-x64.zip"
if (-not (Test-Path -LiteralPath $zip)) { throw "Release ZIP missing: $zip" }
$buildInfo = Get-Content -LiteralPath (Join-Path $repo 'desktop\build\build-info.json') -Raw | ConvertFrom-Json
if ([string]$buildInfo.version -ne $version) { throw "Built version $($buildInfo.version) does not match $version" }

# 4. Verify the package (ZIP contents, build identity match, bundled sidecar health; optional normal GUI smoke)
$verifyArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $scriptsDir 'verify-release.ps1'), '-ZipPath', $zip)
if ($SkipGuiSmoke) { $verifyArgs += '-SkipGuiSmoke' }
& powershell @verifyArgs
if ($LASTEXITCODE -ne 0) { throw "verify-release failed ($LASTEXITCODE)" }

# 5. Publish to releases/ with checksum and keep only the newest two packages
$releaseZip = Join-Path $releasesDir ("DataAgent-$version-portable-win-x64.zip")
$copied = $false
if ((Test-Path -LiteralPath $releaseZip) -and ((Get-FileHash -LiteralPath $releaseZip -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash)) {
    $copied = $true
}
if (-not $copied) { Copy-Item -LiteralPath $zip -Destination $releaseZip -Force }
$hash = (Get-FileHash -LiteralPath $releaseZip -Algorithm SHA256).Hash
Set-Content -LiteralPath ([System.IO.Path]::ChangeExtension($releaseZip, '.sha256')) -Value "$hash  $(Split-Path -Leaf $releaseZip)" -Encoding ascii
$oldReleases = Get-ChildItem -LiteralPath $releasesDir -Filter 'DataAgent-*-portable-win-x64.zip' -File | Sort-Object LastWriteTime -Descending | Select-Object -Skip 2
foreach ($r in $oldReleases) {
    Remove-Item -LiteralPath $r.FullName -Force -ErrorAction SilentlyContinue
    $shaSide = [System.IO.Path]::ChangeExtension($r.FullName, '.sha256')
    if (Test-Path -LiteralPath $shaSide) { Remove-Item -LiteralPath $shaSide -Force -ErrorAction SilentlyContinue }
}
Write-Host "Published release: $releaseZip (SHA-256 $hash)" -ForegroundColor Green

# 6. Install to the official local app directory and update desktop shortcut
if (-not $SkipInstall) {
    $installArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $scriptsDir 'install-local.ps1'), '-ZipPath', $releaseZip)
    if ($AppDir) { $installArgs += @('-AppDir', $AppDir) }
    & powershell @installArgs
    if ($LASTEXITCODE -ne 0) { throw "install-local failed ($LASTEXITCODE)" }
}
Write-Host "RELEASE_OK version=$version build_id=$($buildInfo.build_id) zip=$releaseZip"
