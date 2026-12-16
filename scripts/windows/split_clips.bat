@echo off
rem Split a compilation video into one file per camera clip.
rem Drag the video onto this file, or: split_clips.bat "C:\path\w10.mp4" [prefix]
rem Clips go to a folder next to the video: <name>_clips\, with clips.csv listing the times.
chcp 65001 >nul
if "%~1"=="" (
  echo Drag a video file onto split_clips.bat
  pause
  exit /b 1
)
set "PREFIX=%~2"
if "%PREFIX%"=="" set "PREFIX=%~n1_"
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
"%PY%" scripts\split_clips.py "%~1" --prefix "%PREFIX%"
pause
