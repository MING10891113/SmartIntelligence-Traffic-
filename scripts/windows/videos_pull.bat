@echo off
rem Download every dataset video listed in eval\annotations\videos.csv into data\.
rem Only missing or changed files are downloaded. Uses the GitHub sign-in that git already has.
chcp 65001 >nul
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
"%PY%" scripts\videos.py pull
echo.
"%PY%" scripts\videos.py status
pause
