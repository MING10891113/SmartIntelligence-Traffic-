@echo off
rem One-time upload of the round-3 test clips (18 bad-weather clips + 3 ambulance clips) to the cloud store.
rem Usage: upload_testset3.bat [TestSet folder]   (default: %USERPROFILE%\Desktop\yt-dlp\TrafficVideo\TestSet)
rem Copies them into data\weather and data\ambulance, uploads each with scripts\videos.py push, and fills
rem cloud / size / sha256 in eval\annotations\videos.csv. Afterwards commit videos.csv on a branch and open a PR.
chcp 65001 >nul
setlocal
set "TS=%~1"
if "%TS%"=="" set "TS=%USERPROFILE%\Desktop\yt-dlp\TrafficVideo\TestSet"
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
if not exist "%TS%\weather\w01.mp4" (
  echo Cannot find %TS%\weather\w01.mp4
  pause
  exit /b 1
)
if not exist data\weather mkdir data\weather
if not exist data\ambulance mkdir data\ambulance
copy /y "%TS%\weather\w*.mp4" data\weather\ >nul
copy /y "%TS%\ambulance\amb06_h264.mp4" data\ambulance\amb06.mp4 >nul
copy /y "%TS%\ambulance\amb17.mp4" data\ambulance\ >nul
copy /y "%TS%\ambulance\amb20.mp4" data\ambulance\ >nul
"%PY%" scripts\videos.py push data\weather\w01.mp4 --id w01
"%PY%" scripts\videos.py push data\weather\w02.mp4 --id w02
"%PY%" scripts\videos.py push data\weather\w03_01.mp4 --id w03_01
"%PY%" scripts\videos.py push data\weather\w03_02.mp4 --id w03_02
"%PY%" scripts\videos.py push data\weather\w04.mp4 --id w04
"%PY%" scripts\videos.py push data\weather\w05.mp4 --id w05
"%PY%" scripts\videos.py push data\weather\w06_01.mp4 --id w06_01
"%PY%" scripts\videos.py push data\weather\w06_02.mp4 --id w06_02
"%PY%" scripts\videos.py push data\weather\w07_01.mp4 --id w07_01
"%PY%" scripts\videos.py push data\weather\w07_02.mp4 --id w07_02
"%PY%" scripts\videos.py push data\weather\w09_01.mp4 --id w09_01
"%PY%" scripts\videos.py push data\weather\w09_02.mp4 --id w09_02
"%PY%" scripts\videos.py push data\weather\w09_03.mp4 --id w09_03
"%PY%" scripts\videos.py push data\weather\w09_04.mp4 --id w09_04
"%PY%" scripts\videos.py push data\weather\w09_05.mp4 --id w09_05
"%PY%" scripts\videos.py push data\weather\w09_06.mp4 --id w09_06
"%PY%" scripts\videos.py push data\weather\w09_07.mp4 --id w09_07
"%PY%" scripts\videos.py push data\weather\w09_08.mp4 --id w09_08
"%PY%" scripts\videos.py push data\ambulance\amb06.mp4 --id amb06
"%PY%" scripts\videos.py push data\ambulance\amb17.mp4 --id amb17
"%PY%" scripts\videos.py push data\ambulance\amb20.mp4 --id amb20
echo.
"%PY%" scripts\videos.py status
echo.
echo Done. Commit eval\annotations\videos.csv on a branch (git checkout -b yourname/testset3-upload) and open a pull request.
pause
