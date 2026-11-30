@echo off
rem Measure real-time speed on this computer:  benchmark.bat "D:\videos\cross.mp4"
chcp 65001 >nul
cd /d "%~dp0\..\.."
if "%~1"=="" (
  echo Usage: benchmark.bat "path\to\video.mp4"
  pause
  exit /b 1
)
python scripts\benchmark_realtime.py "%~1" --seconds 15
pause
