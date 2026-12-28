# Builds every benchmark binary (Blood --release + C -O3) into results\tmp\.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "env.ps1")

$repoRoot = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repoRoot "results\tmp"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Set-Location $repoRoot

Write-Host "==> blood build bench.linear_regression.main --release"
& blood build bench.linear_regression.main --release -o (Join-Path $outDir "linear_regression_blood.exe")
if ($LASTEXITCODE -ne 0) { throw "blood build failed ($LASTEXITCODE)" }

Write-Host "==> clang -O3 linear_regression.c"
& clang -O3 -o (Join-Path $outDir "linear_regression_c.exe") (Join-Path $repoRoot "benchmarks\c\linear_regression.c")
if ($LASTEXITCODE -ne 0) { throw "clang failed ($LASTEXITCODE)" }

Write-Host "Built:"
Get-ChildItem $outDir -Filter "linear_regression_*" | ForEach-Object { Write-Host "  $($_.FullName)" }
