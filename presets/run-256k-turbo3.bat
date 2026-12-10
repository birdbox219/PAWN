@echo off
setlocal
set "ROOT=%~dp0.."
if "%~1"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\start-llm.ps1" -Profile 256k-turbo3
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\start-llm.ps1" -Profile 256k-turbo3 -Model "%~1" %2 %3 %4 %5 %6 %7 %8 %9
)
pause