@echo off
rem Wrapper around the blood CLI that loads the repo toolchain (Blood + LLVM + MSVC).
rem Usage: scripts\blood.cmd test
rem        scripts\blood.cmd run --release bench.linear_regression.main
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0blood-run.ps1" %*
