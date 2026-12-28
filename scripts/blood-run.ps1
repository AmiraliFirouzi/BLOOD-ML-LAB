# Runs any Blood command inside the repo toolchain environment.
# Called by scripts\blood.cmd:  scripts\blood.cmd test
# No param() block on purpose: it forwards every argument verbatim (including -o, -k, ...).
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "env.ps1")
& blood @args
exit $LASTEXITCODE
