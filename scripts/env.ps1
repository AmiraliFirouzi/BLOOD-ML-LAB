# Loads the Windows toolchain for this repository into the current PowerShell session.
# Usage (dot-source it so env vars stick):
#     . .\scripts\env.ps1
#     blood test
#
# Toolchains live outside the repo:
#   Blood : %LOCALAPPDATA%\Programs\Blood\bin (official per-user installer) or wherever blood.exe is on PATH
#   LLVM  : %LOCALAPPDATA%\blood-lab\llvm\clang+llvm-*\bin  (or set BLOOD_LLVM_BIN to its bin dir)
# Fallbacks: .tools\llvm under the repo, C:\Program Files\LLVM\bin, clang.exe on PATH.
#
# On Windows, Blood 0.0.26 finds the MSVC CRT libs through LIB/INCLUDE/LIBPATH from vcvars64.bat.
# Without that environment native linking fails with "could not open 'msvcrt.lib'".

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

# 1) Blood compiler.
$bloodBin = Join-Path $env:LOCALAPPDATA "Programs\Blood\bin"
if (-not (Test-Path (Join-Path $bloodBin "blood.exe"))) {
    $bloodCmd = Get-Command blood.exe -ErrorAction SilentlyContinue
    if ($bloodCmd) {
        $bloodBin = Split-Path -Parent $bloodCmd.Source
    } else {
        throw "blood.exe not found. Install Blood 0.0.26 first (see docs/SETUP.md)."
    }
}

# 2) LLVM (clang.exe + lld-link.exe).
$llvmCandidates = New-Object System.Collections.Generic.List[string]
if ($env:BLOOD_LLVM_BIN) { $llvmCandidates.Add($env:BLOOD_LLVM_BIN) }
foreach ($root in @(
    (Join-Path $env:LOCALAPPDATA "blood-lab\llvm"),
    (Join-Path $repoRoot ".tools\llvm")
)) {
    if (Test-Path $root) {
        foreach ($dir in Get-ChildItem $root -Directory) {
            $llvmCandidates.Add((Join-Path $dir.FullName "bin"))
        }
        $llvmCandidates.Add((Join-Path $root "bin"))
    }
}
$llvmCandidates.Add((Join-Path $env:ProgramFiles "LLVM\bin"))
$clangOnPath = Get-Command clang.exe -ErrorAction SilentlyContinue
if ($clangOnPath) { $llvmCandidates.Add((Split-Path -Parent $clangOnPath.Source)) }

$llvmBin = $null
foreach ($candidate in $llvmCandidates) {
    if ($candidate -and (Test-Path (Join-Path $candidate "clang.exe"))) {
        $llvmBin = $candidate
        break
    }
}
if (-not $llvmBin) {
    throw "clang.exe not found. Install LLVM under $env:LOCALAPPDATA\blood-lab\llvm or set BLOOD_LLVM_BIN to its bin folder (see docs/SETUP.md)."
}

# 3) MSVC + Windows SDK environment (LIB, INCLUDE, LIBPATH, WindowsSdkDir, ...) via vcvars64.bat.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found; Visual Studio Build Tools with the C++ x64 toolset is required."
}
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
    Select-Object -First 1
if (-not $vsPath) {
    throw "Visual Studio Build Tools with the C++ x64 toolset were not found."
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars."
}

$envLines = & cmd.exe /c "call `"$vcvars`" >nul 2>&1 && set"
foreach ($line in $envLines) {
    $i = $line.IndexOf('=')
    if ($i -le 0) { continue }
    $name = $line.Substring(0, $i)
    $value = $line.Substring($i + 1)
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
}

$env:Path = "$bloodBin;$llvmBin;" + $env:Path
$env:BLOOD_CC = Join-Path $llvmBin "clang.exe"

# 4) Optional Rust toolchain (outside the repo, installed by rustup).
$rustHome = Join-Path $env:LOCALAPPDATA "Programs\rust"
if (-not (Get-Command rustc.exe -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $rustHome "cargo\bin\rustc.exe"))) {
    if (-not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = Join-Path $rustHome "rustup" }
    if (-not $env:CARGO_HOME) { $env:CARGO_HOME = Join-Path $rustHome "cargo" }
    $env:Path = (Join-Path $rustHome "cargo\bin") + ";" + $env:Path
}

if ($env:BLOOD_ENV_VERBOSE) {
    Write-Host "Blood env ready:"
    Write-Host "  blood  : $bloodBin"
    Write-Host "  clang  : $($env:BLOOD_CC)"
    Write-Host "  vs     : $vsPath"
}
