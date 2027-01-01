@echo off
setlocal
title AIGIS 1.2.2rc1 - Target prediction
if not "%~1"=="" (
  python -m aigis serve --installation "%~f1" --warm --open
) else if defined AIGIS_INSTALLATION (
  python -m aigis serve --installation "%AIGIS_INSTALLATION%" --warm --open
) else if exist "%LOCALAPPDATA%\AIGIS\1.2.2rc1\aigis.json" (
  python -m aigis serve --open
) else (
  echo Starting structure preview. For prediction pass your private installation JSON as the first argument.
  python -m aigis serve --prepare-only --open
)
if errorlevel 1 (
  echo Check the Python 3.11 environment and docs/research-release.md.
  pause
  exit /b 1
)
