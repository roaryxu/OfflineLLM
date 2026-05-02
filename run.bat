@echo off
echo ==========================================
echo        Starting OfflineLLM...
echo ==========================================

if not exist "venv" (
    echo Error: Virtual environment not found.
    echo Please run 'setup.bat' first.
    pause
    exit /b 1
)

REM Activate Virtual Environment
call venv\Scripts\activate.bat

REM Add PyTorch DLLs to PATH (Fixes llama.dll missing dependency)
set "PATH=%CD%\venv\Lib\site-packages\torch\lib;%PATH%"

REM Run Streamlit App
streamlit run src/app.py

pause
