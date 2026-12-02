@echo off
title ML Mastery Local Server
echo Starting ML Mastery server at http://127.0.0.1:8765/ ...
echo Press Ctrl+C in this window to stop the server.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1"
pause
