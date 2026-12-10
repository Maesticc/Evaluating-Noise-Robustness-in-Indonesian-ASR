@echo off
rem Double-click: runs the app on this laptop and shows a public link for users.
title Live Transcribe - public link
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0share.ps1"
pause
