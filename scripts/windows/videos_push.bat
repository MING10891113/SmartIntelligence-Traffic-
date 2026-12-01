@echo off
rem Upload a new video: drag the video file onto this .bat (or run: videos_push.bat "D:\clip.mp4").
rem It asks for a video_id (e.g. v010) and the source link, uploads to the cloud,
rem and adds a row to eval\annotations\videos.csv. Then commit and push videos.csv.
chcp 65001 >nul
set "SRC=%~1"
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
if "%SRC%"=="" set /p "SRC=Video file path: "
set /p "VID=video_id (letters/digits, e.g. v010): "
set /p "URL=Source link (YouTube etc., Enter to skip): "
if "%URL%"=="" (
  "%PY%" scripts\videos.py push "%SRC%" --id %VID%
) else (
  "%PY%" scripts\videos.py push "%SRC%" --id %VID% --source-url "%URL%"
)
pause
