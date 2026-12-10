@echo off
rem Double-click: runs the app on this laptop only (http://127.0.0.1:8000).
title Live Transcribe - local
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000"
%PY% -m app.server
pause
