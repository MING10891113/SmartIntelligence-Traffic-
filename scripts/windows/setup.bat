@echo off
rem One-time setup on a new computer (safe to run again): creates .venv, installs the
rem packages, switches on an NVIDIA graphics card if there is one, downloads the videos.
rem Needed first: Git and Python 3.10 - 3.13.
chcp 65001 >nul
cd /d "%~dp0\..\.."
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto :packages

echo [1/4] creating .venv
set "VER="
for %%V in (3.10 3.13 3.12 3.11) do py -%%V -c "" >nul 2>nul && set "VER=%%V"
if defined VER goto :venv_py
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul || goto :nopython
python -m venv .venv || goto :fail
goto :packages
:venv_py
py -%VER% -m venv .venv || goto :fail

:packages
echo [2/4] project packages (the first time takes several minutes)
"%PY%" -m pip install -r requirements.txt || goto :fail

echo [3/4] graphics card
where nvidia-smi >nul 2>nul || goto :nogpu
"%PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" && goto :gpuok
set "CUDA=cu126"
nvidia-smi --query-gpu=name --format=csv,noheader | findstr /c:"RTX 50" >nul && set "CUDA=cu128"
"%PY%" -m pip uninstall -y torch torchvision
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA% || goto :fail
"%PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || goto :gpubad
:gpuok
echo NVIDIA graphics card is ready.
goto :videos
:gpubad
echo The graphics card could not be used (update the NVIDIA driver). The program will run on the CPU.
goto :videos
:nogpu
echo No NVIDIA graphics card found: the program will run on the CPU.

:videos
echo [4/4] videos
"%PY%" scripts\videos.py pull || goto :fail
echo.
echo Done. Next: double-click demo.bat
pause
exit /b 0

:nopython
echo Python 3.10 - 3.13 was not found. Install it, open a new window and run this again:
echo     winget install -e --id Python.Python.3.11
pause
exit /b 1
:fail
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
