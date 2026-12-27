@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment belum ada. Jalankan setup.bat terlebih dahulu.
    pause
    exit /b 1
)
echo Buka http://127.0.0.1:5000 di browser. Tekan Ctrl+C untuk berhenti.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
pause
