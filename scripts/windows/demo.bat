@echo off
rem Start the program with the web pages. Double-click it, or run from the repo root:
rem   scripts\windows\demo.bat                          the dog video
rem   scripts\windows\demo.bat "data\video.mp4"         another video, 0 (webcam), taipei:138 ...
rem   scripts\windows\demo.bat phone                    also let a phone on the same Wi-Fi open /driver
rem Console http://localhost:8080/ (replay and video list there), driver screen /driver.
rem Stop with Ctrl+C in this window.
chcp 65001 >nul
cd /d "%~dp0\..\.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto :nosetup

set "LAN="
if /i "%~1"=="phone" (
  set "LAN=--web-lan"
  shift
)
set "SRC=%~1"
if not "%SRC%"=="" goto :have_source
set "SRC=data\v011_dogs_crosswalk.mp4"
if exist "%SRC%" goto :have_source
for /r data %%F in (*.mp4) do set "SRC=%%F"
if not exist "%SRC%" goto :novideo

:have_source
rem a graphics card can afford the bigger model and picture
set "MODEL=yolo11n.pt"
set "IMGSZ=640"
"%PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" && set "MODEL=yolo11s.pt" && set "IMGSZ=960"
set "OPEN=--web-open"
if defined NO_BROWSER set "OPEN="
echo Starting with %SRC% (%MODEL%, %IMGSZ%). The first start takes up to a minute...
"%PY%" src\realtime.py "%SRC%" --model %MODEL% --imgsz %IMGSZ% --web %OPEN% --web-hold %LAN% %2 %3 %4 %5 %6 %7
pause
exit /b

:nosetup
echo Run setup.bat first (it is in the same folder as this file).
pause
exit /b 1
:novideo
echo No video in data\. Run videos_pull.bat, or give a source: demo.bat 0
pause
exit /b 1
