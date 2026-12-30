@echo off
rem Compatibility entry point. Keep the offline demo in preview mode.
setlocal
set "AIGIS_INSTALLATION="
call "%~dp0Launch_AIGIS.cmd"
exit /b %ERRORLEVEL%
