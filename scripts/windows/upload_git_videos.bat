@echo off
rem One-time move of Data_2 and Data_7 from Git to the cloud (run once, by one person).
rem The videos are taken from the Git history, uploaded to the release "data-videos",
rem and checked against the checksums already listed in eval\annotations\videos.csv.
chcp 65001 >nul
cd /d "%~dp0\..\.."
call scripts\windows\_python.bat
"%PY%" scripts\videos.py pull data2 data7 || goto :fail
"%PY%" scripts\videos.py status --offline --check || goto :fail
"%PY%" scripts\videos.py push "data\Thrid-Person View\Data_2.mp4" --id data2 --replace || goto :fail
"%PY%" scripts\videos.py push "data\Thrid-Person View\Data_7.mp4" --id data7 --replace || goto :fail
echo.
"%PY%" scripts\videos.py status
git status --short eval\annotations\videos.csv
echo If videos.csv shows no change above, nothing needs to be committed.
pause
exit /b 0
:fail
echo Upload failed; see the message above.
pause
exit /b 1
