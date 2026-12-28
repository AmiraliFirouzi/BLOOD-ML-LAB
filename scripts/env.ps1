# Loads the Windows toolchain for this repository into the current PowerShell session.
# Usage (dot-source it so env vars stick):
#     . .\scripts\env.ps1
#     blood test
#
# It puts the Blood compiler (per-user install) and the repo-local LLVM (clang + lld-link)
# on PATH, sets BLOOD_CC, and imports the MSVC / Windows SDK environment from vcvars64.bat.
# Blood 0.0.25 on Windows finds the MSVC CRT libs through LIB/INCLUDE/LIBPATH, so without
# the vcvars64 environment native linking fails with "could not open 'msvcrt.lib'".

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

# 1) Blood compiler: installed by the official installer under %LOCALAPPDATA%\Programs\Blood.
$bloodBin = Join-Path $env:LOCALAPPDATA "Programs\Blood\bin"
if (-not (Test-Path (Join-Path $bloodBin "blood.exe"))) {
    throw "blood.exe not found at $bloodBin. Install Blood 0.0.25 first (see docs/notes/blood-setup-windows.md)."
}

# 2) LLVM (clang.exe + lld-link.exe) under .tools\llvm\clang+llvm-*\bin.
$llvmBin = $null
$llvmRoot = Join-Path $repoRoot ".tools\llvm"
if (Test-Path $llvmRoot) {
    $candidate = Get-ChildItem $llvmRoot -Directory |
        ForEach-Object { Join-Path $_.FullName "bin" } |
        Where-Object { Test-Path (Join-Path $_ "clang.exe") } |
        Select-Object -First 1
    if ($candidate) { $llvmBin = $candidate }
}
if (-not $llvmBin) {
    throw "clang.exe not found under $llvmRoot. See docs/PROJECT.md (toolchain bootstrap)."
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

if ($env:BLOOD_ENV_VERBOSE) {
    Write-Host "Blood env ready:"
    Write-Host "  blood : $bloodBin"
    Write-Host "  clang : $($env:BLOOD_CC)"
    Write-Host "  vswhere: $vsPath"
}
