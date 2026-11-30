@echo off
rem Install the packages and the CUDA 12.6 build of PyTorch (NVIDIA driver 560 or newer).
chcp 65001 >nul
cd /d "%~dp0\..\.."
echo [1/3] project packages
python -m pip install -r requirements.txt || goto :fail
echo [2/3] GPU build of PyTorch (CUDA 12.6)
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :fail
echo [3/3] check
python -c "import torch; ok=torch.cuda.is_available(); print('CUDA OK:', ok, torch.cuda.get_device_name(0) if ok else '- not using the GPU')"
pause
exit /b 0
:fail
echo Installation failed - see the messages above.
pause
exit /b 1
