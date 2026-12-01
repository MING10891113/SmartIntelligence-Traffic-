@echo off
rem Real-time mode with a live window. Press q in the window to stop.
rem   run_realtime.bat                         built-in webcam (0)
rem   run_realtime.bat "D:\videos\cross.mp4"   video file, played at camera speed
rem   run_realtime.bat rtsp://user:pass@192.168.1.10:554/stream1
rem   run_realtime.bat screen:select            drag a box around any video on screen
rem   run_realtime.bat taipei:138               Taipei City traffic camera 138 (150 s per run)
rem Optional 2nd/3rd arguments: model and image size, e.g.  run_realtime.bat 0 yolo11m.pt 960
chcp 65001 >nul
echo 啟動中：第一次載入 Python 套件與模型約需 30 秒到 1 分鐘，畫面暫時沒有文字是正常的 ...
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
set "SRC=%~1"
if "%SRC%"=="" set "SRC=0"
set "MODEL=%~2"
if "%MODEL%"=="" set "MODEL=yolo11s.pt"
set "IMGSZ=%~3"
if "%IMGSZ%"=="" set "IMGSZ=960"
if not exist outputs\realtime mkdir outputs\realtime
"%PY%" src\realtime.py "%SRC%" --model %MODEL% --imgsz %IMGSZ% --show --save outputs\realtime\live.mp4 --north-deg 0
echo.
echo Recording: outputs\realtime\live.mp4   Alerts: outputs\realtime\events_*.jsonl
pause
