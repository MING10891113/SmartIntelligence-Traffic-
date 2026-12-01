@echo off
rem Get the latest version (branch main), new packages and new videos.
chcp 65001 >nul
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
rem one block: this file may itself change during the pull
(
  git switch main && git pull --ff-only && "%PY%" -m pip install -q -r requirements.txt && "%PY%" scripts\videos.py pull && echo Up to date. || echo Update failed - see the message above.
  pause
  exit /b
)
