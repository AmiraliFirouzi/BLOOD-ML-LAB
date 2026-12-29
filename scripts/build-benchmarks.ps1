# Builds every benchmark binary (Blood --release + C -O3) into results\tmp\.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "env.ps1")

$repoRoot = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repoRoot "results\tmp"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Set-Location $repoRoot

$benchmarks = @("linear_regression", "descriptive_stats", "logistic_regression", "k_nearest_neighbors", "k_means", "decision_tree", "naive_bayes", "pca", "mlp")

foreach ($name in $benchmarks) {
    Write-Host "==> blood build bench.$name.main --release"
    $entry = "bench.$name.main"
    & blood build $entry --release -o (Join-Path $outDir "${name}_blood.exe")
    if ($LASTEXITCODE -ne 0) { throw "blood build $entry failed ($LASTEXITCODE)" }
}

foreach ($name in $benchmarks) {
    Write-Host "==> clang -O3 $name.c"
    & clang -O3 -o (Join-Path $outDir "${name}_c.exe") (Join-Path $repoRoot "benchmarks\c\$name.c")
    if ($LASTEXITCODE -ne 0) { throw "clang $name.c failed ($LASTEXITCODE)" }
}

Write-Host "Built:"
Get-ChildItem $outDir | Where-Object { $_.Name -match '_(blood|c)\.exe$' } | ForEach-Object { Write-Host "  $($_.FullName)" }
