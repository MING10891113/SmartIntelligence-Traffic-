@echo off
rem Download every dataset video listed in eval\annotations\videos.csv into data\.
rem Only missing or changed files are downloaded. Uses the GitHub sign-in that git already has.
chcp 65001 >nul
cd /d "%~dp0\..\.."
python scripts\videos.py pull
echo.
python scripts\videos.py status
pause
