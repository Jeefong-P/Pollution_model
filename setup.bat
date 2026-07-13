@echo off
echo ============================================================
echo   PM2.5 Pollution Analysis - Setup
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.10+
    pause
    exit /b 1
)

echo [1/3] Installing dependencies...
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo [2/3] Running analysis pipeline (data generation + model training)...
python run.py
if errorlevel 1 (
    echo [ERROR] Pipeline failed. Check output above.
    pause
    exit /b 1
)

echo [3/3] Launching dashboard...
echo       Open: http://localhost:8501
echo.
python -m streamlit run dashboard\app.py

pause
