@echo off
rem Real-time analysis with the web pages (control-room console + driver screen).
rem The console opens in your browser; the driver screen is /driver.
rem   run_web.bat                         drag a box around any video on screen
rem   run_web.bat "D:\videos\cross.mp4"   video file
rem   run_web.bat taipei:138              Taipei City traffic camera 138 (150 s per run)
rem   run_web.bat 0                       built-in webcam
rem Phones on the same Wi-Fi can open the driver screen with the address printed below.
rem Stop with Ctrl+C in this window.
chcp 65001 >nul
echo 啟動中：第一次載入 Python 套件與模型約需 30 秒到 1 分鐘，畫面暫時沒有文字是正常的 ...
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
set "SRC=%~1"
if "%SRC%"=="" set "SRC=screen:select"
set "MODEL=%~2"
if "%MODEL%"=="" set "MODEL=yolo11s.pt"
"%PY%" src\realtime.py "%SRC%" --model %MODEL% --imgsz 960 --north-deg 0 --web --web-lan --web-open --web-hold
pause
