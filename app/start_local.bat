@echo off
rem Double-click: runs the app on this laptop only (http://127.0.0.1:8000).
rem Whisper is loaded before the server starts, so the first session does not wait.
title Live Transcribe - local
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
echo Loading Whisper, please wait (about 10-30 s)...
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest http://127.0.0.1:8000/api/models -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process http://127.0.0.1:8000; break}catch{Start-Sleep 1}}"
%PY% -m app.server --preload whisper
pause
