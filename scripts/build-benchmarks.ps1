# Builds every benchmark binary (Blood --release + C -O3) into results\tmp\.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "env.ps1")

$repoRoot = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $repoRoot "results\tmp"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
Set-Location $repoRoot

$benchmarks = @("linear_regression", "descriptive_stats", "logistic_regression", "k_nearest_neighbors", "k_means", "k_medoids", "decision_tree", "naive_bayes", "pca", "mlp")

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

Write-Host "==> clang -O3 k_nearest_neighbors_peak.c"
& clang -O3 -o (Join-Path $outDir "k_nearest_neighbors_peak_c.exe") (Join-Path $repoRoot "benchmarks\c\k_nearest_neighbors_peak.c")
if ($LASTEXITCODE -ne 0) { throw "clang k_nearest_neighbors_peak.c failed ($LASTEXITCODE)" }

Write-Host "==> blood build bench.scaling.main --release"
& blood build bench.scaling.main --release -o (Join-Path $outDir "scaling_blood.exe")
if ($LASTEXITCODE -ne 0) { throw "blood build bench.scaling.main failed ($LASTEXITCODE)" }
Write-Host "==> clang -O3 scaling.c"
& clang -O3 -o (Join-Path $outDir "scaling_c.exe") (Join-Path $repoRoot "benchmarks\c\scaling.c")
if ($LASTEXITCODE -ne 0) { throw "clang scaling.c failed ($LASTEXITCODE)" }

Write-Host "==> blood build bench.real_data.main --release"
& blood build bench.real_data.main --release -o (Join-Path $outDir "real_data_blood.exe")
if ($LASTEXITCODE -ne 0) { throw "blood build bench.real_data.main failed ($LASTEXITCODE)" }

# Optional safe Rust baselines (built when rustc is on PATH or in the rustup location loaded by env.ps1).
if (Get-Command rustc.exe -ErrorAction SilentlyContinue) {
    foreach ($name in @("k_means", "pca", "mlp")) {
        Write-Host "==> rustc -C opt-level=3 $name.rs"
        & rustc -C opt-level=3 -o (Join-Path $outDir "${name}_rust.exe") (Join-Path $repoRoot "benchmarks\rust\$name.rs")
        if ($LASTEXITCODE -ne 0) { throw "rustc $name.rs failed ($LASTEXITCODE)" }
    }
} else {
    Write-Host "rustc not found; skipping optional Rust baselines (see docs/SETUP.md)"
}

Write-Host "Built:"
Get-ChildItem $outDir | Where-Object { $_.Name -match '_(blood|c|rust)\.exe$' } | ForEach-Object { Write-Host "  $($_.FullName)" }
