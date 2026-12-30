param(
    [switch]$IfMissing
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$pkgPath = Join-Path $root "desktop\package.json"
$pkg = Get-Content -LiteralPath $pkgPath -Raw | ConvertFrom-Json
$version = [string]$pkg.version
if (-not $version) { throw "desktop/package.json has no version" }

$backendJson = Join-Path $root "backend\dataagent\build_info.json"
$desktopJson = Join-Path $root "desktop\build\build-info.json"

if ($IfMissing -and (Test-Path -LiteralPath $backendJson) -and (Test-Path -LiteralPath $desktopJson)) {
    $existing = Get-Content -LiteralPath $backendJson -Raw | ConvertFrom-Json
    $existingDesktop = Get-Content -LiteralPath $desktopJson -Raw | ConvertFrom-Json
    if (
        $existing.version -eq $version -and
        $existing.build_id -and $existing.build_id -ne "dev" -and
        $existing.build_id -eq $existingDesktop.build_id
    ) {
        Write-Host "Reusing build info: $($existing.build_id)"
        exit 0
    }
}

function Get-SourceFingerprint([string]$repoRoot) {
    $includeDirs = @("backend\dataagent", "backend\tests", "desktop\src", "scripts")
    $includeFiles = @(
        "backend\launcher.py", "backend\pyproject.toml", "desktop\package.json",
        "desktop\electron-builder.yml", "desktop\electron.vite.config.ts"
    )
    $excludeNames = @("build_info.json")
    $items = New-Object System.Collections.Generic.List[object]
    foreach ($relDir in $includeDirs) {
        $dir = Join-Path $repoRoot $relDir
        if (-not (Test-Path -LiteralPath $dir)) { continue }
        Get-ChildItem -LiteralPath $dir -Recurse -File | Where-Object {
            $_.FullName -notmatch "\\(__pycache__|\.pytest_cache|node_modules)\\" -and
            $_.Extension -notin @(".pyc", ".pyo") -and
            $excludeNames -notcontains $_.Name
        } | ForEach-Object { $items.Add($_) }
    }
    foreach ($relFile in $includeFiles) {
        $p = Join-Path $repoRoot $relFile
        if (Test-Path -LiteralPath $p) { $items.Add((Get-Item -LiteralPath $p)) }
    }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $sb = New-Object System.Text.StringBuilder
    try {
        foreach ($f in ($items | Sort-Object { $_.FullName.Substring($repoRoot.Length + 1).Replace('\', '/') })) {
            $rel = $f.FullName.Substring($repoRoot.Length + 1).Replace('\', '/')
            $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
            $hash = [System.BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '').ToLowerInvariant()
            [void]$sb.Append($rel).Append('|').Append($hash).Append("`n")
        }
        $contentBytes = [System.Text.Encoding]::UTF8.GetBytes($sb.ToString())
        return [System.BitConverter]::ToString($sha.ComputeHash($contentBytes)).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

$fingerprint = Get-SourceFingerprint $root
$shortFingerprint = $fingerprint.Substring(0, 12)
$stamp = [DateTimeOffset]::UtcNow.ToString("yyyyMMdd-HHmmss")
$head = "nogit"
try {
    $h = & git -C $root rev-parse --short HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $h) { $head = $h.Trim() }
} catch { }
$buildId = "$version+$stamp.$head.s$shortFingerprint"
$builtAt = [DateTimeOffset]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
$json = ([ordered]@{
    version = $version
    build_id = $buildId
    built_at = $builtAt
    source_fingerprint = $fingerprint
} | ConvertTo-Json)

New-Item -ItemType Directory -Force -Path (Split-Path $desktopJson) | Out-Null
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($backendJson, $json + "`n", $utf8NoBom)
[System.IO.File]::WriteAllText($desktopJson, $json + "`n", $utf8NoBom)
Write-Host "Build info: $buildId"
