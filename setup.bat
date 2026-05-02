@echo off
echo ==========================================
echo      OfflineLLM Setup
echo ==========================================

REM Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in your PATH.
    pause
    exit /b 1
)

REM Create Virtual Environment
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
) else (
    echo Virtual environment already exists.
)

REM Activate Virtual Environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Download standalone llama.cpp server
echo Downloading llama.cpp standalone binaries...
python download_llama.py

REM Install PyTorch with CUDA support first
echo Installing PyTorch with CUDA 12.x support...
echo (This is a large download, please be patient)
REM NOTE: For CPU-only, remove the --index-url part
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

REM Install other dependencies
echo Installing other dependencies...
echo (This may take a few minutes as it downloads large packages like PyTorch)
python -m pip install -r requirements.txt

echo.
echo ==========================================
echo           Setup Complete!
echo ==========================================
echo You can now run the application using 'run.bat'
pause
