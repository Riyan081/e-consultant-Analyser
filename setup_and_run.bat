@echo off
echo =========================================
echo eConsultation Analyzer v2.0 - Setup
echo =========================================
echo.

echo [1/3] Checking Python installation...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo.
echo [2/3] Installing dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo [3/3] Starting the application...
echo.
echo =========================================
echo Opening eConsultation Analyzer...
echo =========================================
echo.
echo The app will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the application
echo =========================================
echo.

python -m streamlit run complete_app.py

echo.
echo Application stopped.
pause